import copy
from contextlib import redirect_stdout
from dataclasses import FrozenInstanceError
import gc
import hashlib
import io
import inspect
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import weakref

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy import sparse
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from nb_code.texture_projection import atlas_baker as atlas_module
from nb_code.texture_projection.atlas_baker import UvRaster, rasterize_uv_atlas
from nb_code.texture_projection.types import (
    Camera,
    CameraBundle,
    GeometryPart,
    LoadedScene,
)


CUDA_AVAILABLE = torch.cuda.is_available()


class ArtifactSetPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temporary.name) / "output"
        self.output_dir.mkdir()
        self.staging_dir = self.output_dir / ".bake-stage-fixture"
        self.staging_dir.mkdir()
        self.names = ("atlas.png", "source.png", "mesh.glb", "report.json")
        for index, name in enumerate(self.names):
            (self.output_dir / name).write_bytes(f"old-{index}".encode())
            (self.staging_dir / name).write_bytes(f"new-{index}".encode())

    def tearDown(self):
        self.temporary.cleanup()

    def _assert_generation(self, prefix):
        for index, name in enumerate(self.names):
            self.assertEqual(
                (self.output_dir / name).read_bytes(),
                f"{prefix}-{index}".encode(),
            )

    def test_success_replaces_all_four_and_cleans_internal_artifacts(self):
        from nb_code import project_texture

        project_texture._publish_staged_artifacts(
            self.staging_dir, self.output_dir, self.names
        )

        self._assert_generation("new")
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()}, set(self.names)
        )

    def test_failure_on_nth_publish_rename_restores_full_old_generation(self):
        from nb_code import project_texture

        real_replace = project_texture.os.replace
        calls = 0

        def fail_second_stage_publish(source, destination):
            nonlocal calls
            calls += 1
            if calls == len(self.names) + 2:
                raise OSError("injected publish rename failure")
            real_replace(source, destination)

        with mock.patch.object(
            project_texture,
            "_replace_artifact",
            side_effect=fail_second_stage_publish,
        ):
            with self.assertRaisesRegex(OSError, "injected publish"):
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        self._assert_generation("old")
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()}, set(self.names)
        )

    def test_cleanup_failures_do_not_mask_primary_publish_exception(self):
        from nb_code import project_texture

        real_replace = project_texture.os.replace
        calls = 0

        def fail_publish(source, destination):
            nonlocal calls
            calls += 1
            if calls == len(self.names) + 1:
                raise OSError("primary publish failure")
            real_replace(source, destination)

        with mock.patch.object(
            project_texture, "_replace_artifact", side_effect=fail_publish
        ), mock.patch.object(
            project_texture.shutil,
            "rmtree",
            side_effect=OSError("cleanup failure"),
        ):
            with self.assertRaisesRegex(OSError, "primary publish failure"):
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        self._assert_generation("old")

    def test_one_shot_restore_failure_retries_to_full_old_generation(self):
        from nb_code import project_texture

        real_replace = project_texture.os.replace
        restore_failures = 0

        def fail_publish_and_first_report_restore(source, destination):
            nonlocal restore_failures
            source = Path(source)
            destination = Path(destination)
            if source.parent == self.staging_dir and source.name == "source.png":
                raise OSError("primary publish failure")
            if (
                source.name == "report.json"
                and destination.parent == self.output_dir
                and source.parent != self.staging_dir
                and restore_failures == 0
            ):
                restore_failures += 1
                raise OSError("transient restore failure")
            real_replace(source, destination)

        with mock.patch.object(
            project_texture,
            "_replace_artifact",
            side_effect=fail_publish_and_first_report_restore,
        ):
            with self.assertRaisesRegex(OSError, "primary publish failure"):
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        self.assertEqual(restore_failures, 1)
        self._assert_generation("old")
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()}, set(self.names)
        )

    def test_persistent_restore_failure_preserves_recovery_and_is_explicit(self):
        from nb_code import project_texture

        real_replace = project_texture.os.replace

        def fail_publish_and_report_restore(source, destination):
            source = Path(source)
            destination = Path(destination)
            if source.parent == self.staging_dir and source.name == "source.png":
                raise OSError("primary publish failure")
            if (
                source.name == "report.json"
                and destination.parent == self.output_dir
                and source.parent != self.staging_dir
            ):
                raise OSError("persistent restore failure")
            real_replace(source, destination)

        with mock.patch.object(
            project_texture,
            "_replace_artifact",
            side_effect=fail_publish_and_report_restore,
        ):
            with self.assertRaises(project_texture.ArtifactRollbackError) as context:
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        error = context.exception
        self.assertIsInstance(error.primary_exception, OSError)
        self.assertIn("primary publish failure", str(error.primary_exception))
        self.assertEqual(error.recovery_directory, self.staging_dir)
        self.assertTrue(error.recovery_directory.is_dir())
        self.assertTrue(any("report.json" in item for item in error.failed_actions))
        self.assertTrue(
            any(
                path.read_bytes() == b"old-3"
                for path in error.recovery_directory.rglob("report.json")
            )
        )

    def test_one_shot_rollback_unlink_failure_retries_in_reverse_order(self):
        from nb_code import project_texture

        for name in self.names:
            (self.output_dir / name).unlink()
        real_replace = project_texture.os.replace
        unlink_attempts = []

        def fail_third_publish(source, destination):
            source = Path(source)
            if source.parent == self.staging_dir and source.name == "mesh.glb":
                raise OSError("primary publish failure")
            real_replace(source, destination)

        def fail_first_source_unlink(path):
            path = Path(path)
            unlink_attempts.append(path.name)
            if unlink_attempts == ["source.png"]:
                raise OSError("transient unlink failure")
            path.unlink(missing_ok=True)

        with mock.patch.object(
            project_texture,
            "_replace_artifact",
            side_effect=fail_third_publish,
        ), mock.patch.object(
            project_texture,
            "_unlink_artifact",
            side_effect=fail_first_source_unlink,
        ):
            with self.assertRaisesRegex(OSError, "primary publish failure"):
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        self.assertEqual(unlink_attempts, ["source.png", "source.png", "atlas.png"])
        self.assertEqual(list(self.output_dir.iterdir()), [])

    def test_backup_restores_run_in_strict_reverse_order(self):
        from nb_code import project_texture

        real_replace = project_texture.os.replace
        restores = []

        def record_restore_order(source, destination):
            source = Path(source)
            destination = Path(destination)
            if source.parent == self.staging_dir and source.name == "atlas.png":
                raise OSError("primary publish failure")
            if (
                source.parent != self.staging_dir
                and destination.parent == self.output_dir
            ):
                restores.append(source.name)
            real_replace(source, destination)

        with mock.patch.object(
            project_texture, "_replace_artifact", side_effect=record_restore_order
        ):
            with self.assertRaisesRegex(OSError, "primary publish failure"):
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        self.assertEqual(restores, list(reversed(self.names)))
        self._assert_generation("old")

    def test_postcommit_cleanup_and_fsync_failures_are_nonfatal(self):
        from nb_code import project_texture

        fsync_calls = 0

        def fail_postcommit_fsync(_path):
            nonlocal fsync_calls
            fsync_calls += 1
            if fsync_calls > 1:
                raise OSError("postcommit fsync failure")

        with mock.patch.object(
            project_texture.shutil,
            "rmtree",
            side_effect=OSError("postcommit cleanup failure"),
        ), mock.patch.object(
            project_texture,
            "_fsync_directory",
            side_effect=fail_postcommit_fsync,
        ):
            with self.assertWarnsRegex(RuntimeWarning, str(self.staging_dir)):
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        self._assert_generation("new")
        self.assertEqual(fsync_calls, 2)
        self.assertTrue(self.staging_dir.is_dir())

    def test_backup_rename_then_keyboard_interrupt_is_reconciled(self):
        from nb_code import project_texture

        real_replace = project_texture.os.replace

        def rename_backup_then_interrupt(source, destination):
            source = Path(source)
            real_replace(source, destination)
            if source == self.output_dir / "source.png":
                raise KeyboardInterrupt("after backup rename")

        with mock.patch.object(
            project_texture,
            "_replace_artifact",
            side_effect=rename_backup_then_interrupt,
        ):
            with self.assertRaisesRegex(KeyboardInterrupt, "after backup"):
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        self._assert_generation("old")
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()}, set(self.names)
        )

    def test_publish_rename_then_system_exit_with_old_restores_all_old(self):
        from nb_code import project_texture

        real_replace = project_texture.os.replace

        def rename_publish_then_exit(source, destination):
            source = Path(source)
            real_replace(source, destination)
            if source == self.staging_dir / "source.png":
                raise SystemExit("after publish rename")

        with mock.patch.object(
            project_texture,
            "_replace_artifact",
            side_effect=rename_publish_then_exit,
        ):
            with self.assertRaisesRegex(SystemExit, "after publish"):
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        self._assert_generation("old")
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()}, set(self.names)
        )

    def test_publish_rename_then_system_exit_without_old_removes_new_file(self):
        from nb_code import project_texture

        for name in self.names:
            (self.output_dir / name).unlink()
        real_replace = project_texture.os.replace

        def rename_publish_then_exit(source, destination):
            source = Path(source)
            real_replace(source, destination)
            if source == self.staging_dir / "source.png":
                raise SystemExit("after publish rename")

        with mock.patch.object(
            project_texture,
            "_replace_artifact",
            side_effect=rename_publish_then_exit,
        ):
            with self.assertRaisesRegex(SystemExit, "after publish"):
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        self.assertEqual(list(self.output_dir.iterdir()), [])

    def test_rejects_unsafe_or_duplicate_names_without_mutation(self):
        from nb_code import project_texture

        invalid_sets = (
            ("",),
            (".",),
            ("..",),
            ("/absolute.png",),
            ("../outside.png",),
            (r"..\outside.png",),
            ("nested/file.png",),
            (".recovery-backups",),
            ("atlas.png", "atlas.png"),
        )
        for invalid_names in invalid_sets:
            with self.subTest(names=invalid_names):
                with tempfile.TemporaryDirectory() as root_value:
                    root = Path(root_value)
                    output_dir = root / "output"
                    staging_dir = output_dir / ".stage"
                    staging_dir.mkdir(parents=True)
                    (output_dir / "sentinel").write_bytes(b"old")
                    (staging_dir / "atlas.png").write_bytes(b"new")
                    outside = root / "outside.png"
                    outside.write_bytes(b"outside")

                    with mock.patch.object(
                        project_texture,
                        "_replace_artifact",
                        side_effect=AssertionError("mutation attempted"),
                    ), mock.patch.object(
                        project_texture,
                        "_fsync_directory",
                        side_effect=AssertionError("mutation attempted"),
                    ):
                        with self.assertRaises(ValueError):
                            project_texture._publish_staged_artifacts(
                                staging_dir, output_dir, invalid_names
                            )

                    self.assertEqual(outside.read_bytes(), b"outside")
                    self.assertEqual(
                        (output_dir / "sentinel").read_bytes(), b"old"
                    )
                    self.assertFalse(
                        (staging_dir / ".recovery-backups").exists()
                    )

    def test_rejects_missing_or_nonregular_staged_source_before_backups(self):
        from nb_code import project_texture

        (self.staging_dir / "mesh.glb").unlink()
        (self.staging_dir / "mesh.glb").mkdir()
        before = {
            name: (self.output_dir / name).read_bytes() for name in self.names
        }

        with self.assertRaisesRegex(ValueError, "regular staged file"):
            project_texture._publish_staged_artifacts(
                self.staging_dir, self.output_dir, self.names
            )

        for name, payload in before.items():
            self.assertEqual((self.output_dir / name).read_bytes(), payload)
        self.assertFalse((self.staging_dir / ".recovery-backups").exists())

    def test_rejects_relative_final_symlink_before_any_mutation(self):
        from nb_code import project_texture

        for dangling in (False, True):
            with self.subTest(
                dangling=dangling
            ), tempfile.TemporaryDirectory() as root:
                output_dir = Path(root) / "output"
                staging_dir = output_dir / ".stage"
                staging_dir.mkdir(parents=True)
                for index, name in enumerate(self.names):
                    (staging_dir / name).write_bytes(f"new-{index}".encode())
                    if name != "atlas.png":
                        (output_dir / name).write_bytes(f"old-{index}".encode())
                target = output_dir / "relative-target.bin"
                if not dangling:
                    target.write_bytes(b"symlink target")
                final_symlink = output_dir / "atlas.png"
                final_symlink.symlink_to("relative-target.bin")

                with mock.patch.object(
                    project_texture,
                    "_replace_artifact",
                    side_effect=AssertionError("mutation attempted"),
                ):
                    with self.assertRaisesRegex(ValueError, "regular final file"):
                        project_texture._publish_staged_artifacts(
                            staging_dir, output_dir, self.names
                        )

                self.assertTrue(final_symlink.is_symlink())
                self.assertEqual(os.readlink(final_symlink), "relative-target.bin")
                for index, name in enumerate(self.names[1:], start=1):
                    self.assertEqual(
                        (output_dir / name).read_bytes(), f"old-{index}".encode()
                    )
                self.assertFalse((staging_dir / ".recovery-backups").exists())

    def test_restore_rename_then_keyboard_interrupt_uses_final_identity(self):
        from nb_code import project_texture

        real_replace = project_texture.os.replace
        interrupted = False

        def fail_publish_then_interrupt_after_restore(source, destination):
            nonlocal interrupted
            source = Path(source)
            destination = Path(destination)
            if source.parent == self.staging_dir and source.name == "source.png":
                raise OSError("primary publish failure")
            if (
                source.parent.name == ".recovery-backups"
                and source.name == "report.json"
                and not interrupted
            ):
                backup_identity = source.lstat().st_dev, source.lstat().st_ino
                real_replace(source, destination)
                final_identity = (
                    destination.lstat().st_dev,
                    destination.lstat().st_ino,
                )
                self.assertEqual(final_identity, backup_identity)
                interrupted = True
                raise KeyboardInterrupt("after restore rename")
            real_replace(source, destination)

        with mock.patch.object(
            project_texture,
            "_replace_artifact",
            side_effect=fail_publish_then_interrupt_after_restore,
        ):
            with self.assertRaisesRegex(OSError, "primary publish failure"):
                project_texture._publish_staged_artifacts(
                    self.staging_dir, self.output_dir, self.names
                )

        self.assertTrue(interrupted)
        self._assert_generation("old")
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()}, set(self.names)
        )


class BestViewBakeCliParserTests(unittest.TestCase):
    def test_help_lists_all_controls_and_defaults(self):
        script = Path(__file__).parents[1] / "project_texture.py"
        result = subprocess.run(
            [sys.executable, str(script), "bake-best-view", "--help"],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        for text in (
            "--scene-dir",
            "--output-dir",
            "--part-name",
            "--scene-frame",
            "--visibility-size",
            "--atlas-size",
            "--padding-pixels",
            "--gutter-padding-pixels",
            "--sample-chunk",
            "--near",
            "--far",
            "--device",
            "--texture-refinement",
            "--refinement-lowpass-sigma",
            "--refinement-strength",
            "(default: chunk_007)",
            "(default: glb-zup)",
            "(default: 1024)",
            "(default: 4096)",
            "(default: 4)",
            "(default: 1000000)",
            "(default: 0.01)",
            "(default: 1000.0)",
            "(default: cuda)",
            "(default: replace)",
            "(default: 8.0)",
        ):
            self.assertIn(text, result.stdout)

    def test_parser_rejects_unsupported_texture_refinement_mode(self):
        from nb_code.project_texture import _build_parser

        with self.assertRaises(SystemExit):
            _build_parser().parse_args(
                [
                    "bake-best-view",
                    "--scene-dir",
                    "scene",
                    "--output-dir",
                    "output",
                    "--texture-refinement",
                    "unsupported",
                ]
            )

    def test_parser_uses_exact_defaults(self):
        from nb_code.project_texture import _build_parser

        arguments = _build_parser().parse_args(
            [
                "bake-best-view",
                "--scene-dir",
                "scene",
                "--output-dir",
                "output",
            ]
        )

        self.assertEqual(arguments.scene_dir, Path("scene"))
        self.assertEqual(arguments.output_dir, Path("output"))
        self.assertEqual(arguments.part_name, "chunk_007")
        self.assertEqual(arguments.scene_frame, "glb-zup")
        self.assertEqual(arguments.visibility_size, 1024)
        self.assertEqual(arguments.atlas_size, 4096)
        self.assertEqual(arguments.padding_pixels, 4)
        self.assertEqual(arguments.gutter_padding_pixels, 0)
        self.assertEqual(arguments.sample_chunk, 1_000_000)
        self.assertEqual(arguments.near, 0.01)
        self.assertEqual(arguments.far, 1000.0)
        self.assertEqual(arguments.device, "cuda")
        self.assertEqual(arguments.assignment_mode, "face")
        self.assertEqual(arguments.texture_refinement, "replace")
        self.assertEqual(arguments.refinement_lowpass_sigma, 8.0)
        self.assertEqual(arguments.refinement_strength, 1.0)

    def test_region_parser_adds_region_controls_with_exact_defaults(self):
        from nb_code.project_texture import _build_parser

        arguments = _build_parser().parse_args(
            [
                "bake-region-view",
                "--scene-dir",
                "scene",
                "--output-dir",
                "output",
            ]
        )

        self.assertEqual(arguments.assignment_mode, "region")
        self.assertEqual(arguments.region_max_normal_angle, 20.0)
        self.assertEqual(arguments.region_min_camera_coverage, 0.60)
        self.assertEqual(
            arguments.region_min_projected_component_area_ratio, 0.0
        )
        self.assertEqual(arguments.region_max_fallback_hole_area_ratio, 0.0)
        self.assertEqual(arguments.texture_refinement, "replace")
        self.assertEqual(arguments.refinement_lowpass_sigma, 8.0)
        self.assertEqual(arguments.refinement_strength, 1.0)


class BestViewBakeInputDigestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.scene_path = self.root / "scene.glb"
        self.cameras_path = self.root / "cameras.json"
        self.transforms_path = self.root / "chunk_transforms.json"
        self.image_a = self.root / "camera-a.png"
        self.image_b = self.root / "camera-b.png"
        for path, payload in (
            (self.scene_path, b"scene payload"),
            (self.cameras_path, b"camera metadata"),
            (self.transforms_path, b"transform metadata"),
            (self.image_a, b"camera image a"),
            (self.image_b, b"camera image b"),
        ):
            path.write_bytes(payload)

    def tearDown(self):
        self.temporary.cleanup()

    def _camera(self, index, path):
        return Camera(index, path, np.eye(3), np.eye(4), 1, 1)

    def test_summary_streams_hashes_and_deduplicates_camera_files(self):
        from nb_code import project_texture

        read_sizes = []

        class BoundedReader:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.stream.close()

            def read(self, size=-1):
                read_sizes.append(size)
                if size <= 0 or size > 3:
                    raise AssertionError(f"unbounded read: {size}")
                return self.stream.read(size)

        def bounded_open(path, mode):
            return BoundedReader(open(path, mode))

        cameras = (
            self._camera(7, self.image_b),
            self._camera(2, self.image_a),
            self._camera(9, self.image_a),
        )
        summary = project_texture._build_bake_input_summary(
            self.scene_path,
            self.cameras_path,
            self.transforms_path,
            cameras,
            chunk_size=3,
            file_opener=bounded_open,
        )

        self.assertTrue(read_sizes)
        self.assertTrue(all(0 < size <= 3 for size in read_sizes))
        self.assertEqual(
            summary["scene_glb"]["sha256"],
            hashlib.sha256(b"scene payload").hexdigest(),
        )
        manifest = summary["camera_images"]
        self.assertEqual(manifest["reference_count"], 3)
        self.assertEqual(manifest["file_count"], 2)
        self.assertEqual(
            [record["path"] for record in manifest["files"]],
            sorted(str(path.resolve()) for path in (self.image_a, self.image_b)),
        )
        self.assertEqual(manifest["files"][0]["camera_indices"], [2, 9])
        canonical_files = json.dumps(
            manifest["files"],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        self.assertEqual(
            manifest["manifest_sha256"],
            hashlib.sha256(canonical_files).hexdigest(),
        )
        json.dumps(summary, allow_nan=False)

    def test_summary_is_deterministic_across_camera_order_and_tracks_changes(self):
        from nb_code import project_texture

        cameras = (
            self._camera(3, self.image_a),
            self._camera(1, self.image_b),
        )
        first = project_texture._build_bake_input_summary(
            self.scene_path,
            self.cameras_path,
            self.transforms_path,
            cameras,
        )
        reordered = project_texture._build_bake_input_summary(
            self.scene_path,
            self.cameras_path,
            self.transforms_path,
            tuple(reversed(cameras)),
        )
        self.assertEqual(first, reordered)

        self.image_a.write_bytes(b"changed camera image")
        changed = project_texture._build_bake_input_summary(
            self.scene_path,
            self.cameras_path,
            self.transforms_path,
            cameras,
        )
        self.assertNotEqual(
            first["camera_images"]["manifest_sha256"],
            changed["camera_images"]["manifest_sha256"],
        )

    def test_summary_rejects_missing_camera_source(self):
        from nb_code import project_texture

        self.image_a.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "camera-a.png"):
            project_texture._build_bake_input_summary(
                self.scene_path,
                self.cameras_path,
                self.transforms_path,
                (self._camera(0, self.image_a),),
            )


class BestViewBakeCliOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.scene_dir = self.root / "scene"
        self.output_dir = self.root / "output"
        self.scene_dir.mkdir()
        for name in ("scene.glb", "cameras.json", "chunk_transforms.json"):
            (self.scene_dir / name).write_bytes(b"fixture")

        self.camera_path = self.scene_dir / "camera.png"
        camera_pixels = np.zeros((4, 4, 3), dtype=np.uint8)
        camera_pixels[..., 0] = 180
        camera_pixels[..., 1] = np.arange(4, dtype=np.uint8)[None, :] * 20
        camera_pixels[..., 2] = 40
        Image.fromarray(camera_pixels, mode="RGB").save(self.camera_path)
        texture = Image.new("RGBA", (2, 2), (10, 20, 30, 255))
        self.part = GeometryPart(
            name="chunk_007",
            vertices_world=np.array(
                [[-0.25, -0.25, 1.0], [0.25, -0.25, 1.0], [-0.25, 0.25, 1.0]],
                dtype=np.float64,
            ),
            faces=np.array([[0, 1, 2]], dtype=np.int64),
            normals_world=np.tile([[0.0, 0.0, 1.0]], (3, 1)),
            uv=np.array([[0, 1], [1, 1], [0, 0]], dtype=np.float64),
            material=PBRMaterial(name="fixture", baseColorTexture=texture),
            base_color=texture,
            vertex_offset=0,
            face_offset=0,
        )
        self.scene = LoadedScene(
            self.scene_dir / "scene.glb",
            trimesh.Scene(),
            (self.part,),
            3,
            1,
        )
        self.bundle = CameraBundle(
            (
                Camera(
                    0,
                    self.camera_path,
                    np.array(
                        [[0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]]
                    ),
                    np.eye(4),
                    4,
                    4,
                ),
            ),
            np.eye(4),
        )

    def tearDown(self):
        self.temporary.cleanup()

    def _arguments(self, *extra):
        return [
            "bake-best-view",
            "--scene-dir",
            str(self.scene_dir),
            "--output-dir",
            str(self.output_dir),
            "--scene-frame",
            "original-world",
            "--visibility-size",
            "8",
            "--atlas-size",
            "4",
            "--padding-pixels",
            "1",
            "--gutter-padding-pixels",
            "1",
            "--sample-chunk",
            "3",
            "--device",
            "cpu",
            *extra,
        ]

    @staticmethod
    def _output_names():
        return {
            "chunk_007_best_view_atlas.png",
            "chunk_007_source_camera.png",
            "chunk_007_gutter_fill.png",
            "chunk_007_best_view_textured.glb",
            "chunk_007_bake_report.json",
        }

    def _seed_old_outputs(self):
        self.output_dir.mkdir(exist_ok=True)
        old = {}
        for index, name in enumerate(sorted(self._output_names())):
            payload = f"old-final-{index}".encode()
            (self.output_dir / name).write_bytes(payload)
            old[name] = payload
        return old

    def _assert_old_outputs_unchanged(self, old):
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()}, set(old)
        )
        for name, payload in old.items():
            self.assertEqual((self.output_dir / name).read_bytes(), payload)

    def test_rejects_invalid_numeric_controls_before_loading_inputs(self):
        from nb_code.project_texture import main

        cases = (
            ("--visibility-size", "0", "visibility_size"),
            ("--atlas-size", "-1", "atlas_size"),
            ("--padding-pixels", "-1", "padding_pixels"),
            ("--gutter-padding-pixels", "-1", "gutter_padding_pixels"),
            ("--sample-chunk", "0", "sample_chunk"),
            ("--near", "0", "near/far"),
            ("--far", "0.005", "near/far"),
            ("--refinement-lowpass-sigma", "0", "lowpass_sigma"),
            ("--refinement-lowpass-sigma", "nan", "lowpass_sigma"),
            ("--refinement-strength", "-0.1", "refinement_strength"),
            ("--refinement-strength", "2.1", "refinement_strength"),
        )
        for flag, value, message in cases:
            with self.subTest(flag=flag, value=value):
                with self.assertRaisesRegex(ValueError, message):
                    main(self._arguments(flag, value))

    def test_region_mode_rejects_invalid_thresholds_before_loading_inputs(self):
        from nb_code.project_texture import main

        for flag, value, message in (
            ("--region-max-normal-angle", "181", "normal_angle"),
            ("--region-min-camera-coverage", "1.1", "camera_coverage"),
            (
                "--region-min-projected-component-area-ratio",
                "1.1",
                "projected_component",
            ),
            (
                "--region-max-fallback-hole-area-ratio",
                "-0.1",
                "fallback_hole",
            ),
        ):
            with self.subTest(flag=flag):
                arguments = self._arguments(flag, value)
                arguments[0] = "bake-region-view"
                with self.assertRaisesRegex(ValueError, message):
                    main(arguments)

    def test_rejects_missing_required_scene_inputs(self):
        from nb_code.project_texture import main

        (self.scene_dir / "scene.glb").unlink()

        with self.assertRaisesRegex(FileNotFoundError, "scene.glb"):
            main(self._arguments())

    def test_rejects_multiple_selected_instances_before_camera_loading(self):
        from nb_code import project_texture

        duplicate = GeometryPart(
            name=self.part.name,
            vertices_world=self.part.vertices_world,
            faces=self.part.faces,
            normals_world=self.part.normals_world,
            uv=self.part.uv,
            material=self.part.material,
            base_color=self.part.base_color,
            vertex_offset=3,
            face_offset=1,
        )
        scene = LoadedScene(
            self.scene.source_path,
            trimesh.Scene(),
            (self.part, duplicate),
            6,
            2,
        )

        with mock.patch.object(
            project_texture, "load_glb_scene", return_value=scene
        ), mock.patch.object(project_texture, "load_camera_bundle") as load_cameras:
            with self.assertRaisesRegex(ValueError, "exactly one"):
                project_texture.main(self._arguments())

        load_cameras.assert_not_called()

    def test_end_to_end_writes_reloadable_outputs_and_finite_report(self):
        from nb_code import project_texture

        old = self._seed_old_outputs()
        face_ids = np.full((4, 4), -1, dtype=np.int32)
        face_ids[1:3, 1:3] = 0
        positions = np.full((4, 4, 3), np.nan, dtype=np.float32)
        positions[1:3, 1:3] = [0.0, 0.0, 1.0]
        positions[1, 1] = np.nan
        raster = UvRaster(face_ids, positions)

        stdout = io.StringIO()
        with mock.patch.object(
            project_texture, "load_glb_scene", return_value=self.scene
        ), mock.patch.object(
            project_texture, "load_camera_bundle", return_value=self.bundle
        ), mock.patch.object(
            project_texture,
            "_quick_best_view_assignments_compact",
            return_value=(
                np.array([0], dtype=np.int32),
                np.array([2.0], dtype=np.float32),
            ),
        ), mock.patch.object(
            project_texture, "rasterize_uv_atlas", return_value=raster
        ), mock.patch.object(
            project_texture, "refine_observation_high_frequency"
        ) as refine_texture, redirect_stdout(stdout):
            result = project_texture.main(
                self._arguments("--camera-indices", "0")
            )

        self.assertEqual(result, 0)
        refine_texture.assert_not_called()
        self.assertIn("end_to_end_seconds:", stdout.getvalue())
        expected_names = self._output_names()
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()}, expected_names
        )
        for name, payload in old.items():
            self.assertNotEqual((self.output_dir / name).read_bytes(), payload)
        with Image.open(self.output_dir / "chunk_007_best_view_atlas.png") as image:
            self.assertEqual(image.mode, "RGBA")
            self.assertEqual(image.size, (4, 4))
            self.assertGreater(np.asarray(image)[..., 0].max(), 10)
        with Image.open(self.output_dir / "chunk_007_source_camera.png") as image:
            self.assertEqual(image.mode, "RGBA")
            self.assertEqual(image.size, (4, 4))
        with Image.open(self.output_dir / "chunk_007_gutter_fill.png") as image:
            self.assertEqual(image.mode, "RGBA")
            self.assertEqual(image.size, (4, 4))
            self.assertEqual(np.count_nonzero(np.asarray(image)[..., 3]), 8)

        reloaded = trimesh.load(
            self.output_dir / "chunk_007_best_view_textured.glb",
            force="scene",
            process=False,
        )
        self.assertEqual(len(reloaded.geometry), 1)
        report = json.loads(
            (self.output_dir / "chunk_007_bake_report.json").read_text()
        )
        self.assertEqual(report["selected"], {
            "part_count": 1,
            "vertex_count": 3,
            "face_count": 1,
        })
        self.assertEqual(report["cameras_considered"], 1)
        self.assertEqual(report["camera_filter"]["requested_indices"], [0])
        self.assertEqual(report["camera_filter"]["resolved_indices"], [0])
        self.assertEqual(report["observed_faces"]["count"], 1)
        self.assertEqual(report["atlas_covered_texels"]["count"], 4)
        provenance = report["covered_texel_provenance"]
        self.assertEqual(provenance["direct_projected"]["count"], 3)
        self.assertEqual(provenance["padding_filled"]["count"], 1)
        self.assertEqual(
            provenance["unchanged_original_fallback"]["count"], 0
        )
        self.assertEqual(
            sum(item["count"] for item in provenance.values()),
            report["atlas_covered_texels"]["count"],
        )
        inputs = report["inputs"]
        for key, path in (
            ("scene_glb", self.scene_dir / "scene.glb"),
            ("cameras_json", self.scene_dir / "cameras.json"),
            ("chunk_transforms_json", self.scene_dir / "chunk_transforms.json"),
        ):
            self.assertEqual(
                inputs[key]["sha256"],
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        self.assertEqual(inputs["camera_images"]["reference_count"], 1)
        self.assertEqual(inputs["camera_images"]["file_count"], 1)
        self.assertEqual(
            inputs["camera_images"]["files"][0]["sha256"],
            hashlib.sha256(self.camera_path.read_bytes()).hexdigest(),
        )
        self.assertTrue(
            report["input_stability"]["verified_before_publication"]
        )
        self.assertEqual(report["visibility_size"], 8)
        self.assertEqual(report["atlas_size"], 4)
        self.assertEqual(report["padding_pixels"], 1)
        self.assertEqual(report["gutter_padding_pixels"], 1)
        self.assertEqual(report["gutter_filled"]["count"], 8)
        self.assertEqual(report["sample_chunk"], 3)
        self.assertEqual(report["scene_frame"], "original-world")
        self.assertEqual(report["texture_refinement"], {"mode": "replace"})
        self.assertEqual(set(report["outputs"].values()), expected_names)
        self.assertNotIn("total", report.get("runtime_seconds", {}))
        self.assertIn("prepublication_seconds", report)
        self.assertIn("artifact_staging", report["stage_runtime_seconds"])
        self.assertIn("input_digest", report["stage_runtime_seconds"])
        self.assertIn(
            "input_stability_verification", report["stage_runtime_seconds"]
        )
        self.assertIn("report_serialization", report["stage_runtime_seconds"])
        self.assertIn("cannot be embedded", report["timing_note"])
        self.assertEqual(
            report["publication"]["mode"],
            "exception-atomic-with-recovery",
        )
        self.assertIn("not crash-atomic", report["publication"]["limitation"])

        def assert_finite_json(value):
            if isinstance(value, dict):
                for item in value.values():
                    assert_finite_json(item)
            elif isinstance(value, list):
                for item in value:
                    assert_finite_json(item)
            elif isinstance(value, float):
                self.assertTrue(np.isfinite(value))

        assert_finite_json(report)

    def test_high_frequency_refinement_writes_diagnostics_and_report(self):
        from nb_code import project_texture

        face_ids = np.full((4, 4), -1, dtype=np.int32)
        face_ids[1:3, 1:3] = 0
        positions = np.full((4, 4, 3), np.nan, dtype=np.float32)
        positions[1:3, 1:3] = [0.0, 0.0, 1.0]
        positions[1, 1] = np.nan
        raster = UvRaster(face_ids, positions)

        with mock.patch.object(
            project_texture, "load_glb_scene", return_value=self.scene
        ), mock.patch.object(
            project_texture, "load_camera_bundle", return_value=self.bundle
        ), mock.patch.object(
            project_texture,
            "_quick_best_view_assignments_compact",
            return_value=(
                np.array([0], dtype=np.int32),
                np.array([2.0], dtype=np.float32),
            ),
        ), mock.patch.object(
            project_texture, "rasterize_uv_atlas", return_value=raster
        ):
            result = project_texture.main(
                self._arguments(
                    "--texture-refinement",
                    "high-frequency-residual",
                    "--refinement-lowpass-sigma",
                    "1",
                    "--refinement-strength",
                    "1",
                )
            )

        self.assertEqual(result, 0)
        expected = self._output_names() | {
            "chunk_007_refinement_alpha.png",
            "chunk_007_refinement_high_frequency.png",
        }
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()}, expected
        )
        with Image.open(
            self.output_dir / "chunk_007_refinement_alpha.png"
        ) as image:
            self.assertEqual(image.mode, "L")
            self.assertEqual(image.size, (4, 4))
        with Image.open(
            self.output_dir / "chunk_007_refinement_high_frequency.png"
        ) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (4, 4))

        report = json.loads(
            (self.output_dir / "chunk_007_bake_report.json").read_text()
        )
        refinement = report["texture_refinement"]
        self.assertEqual(refinement["mode"], "high-frequency-residual")
        self.assertEqual(refinement["lowpass_sigma"], 1.0)
        self.assertEqual(refinement["strength"], 1.0)
        self.assertEqual(refinement["direct_texel_count"], 3)
        self.assertLessEqual(refinement["changed_texel_count"], 3)
        self.assertGreaterEqual(refinement["clipped_channel_count"], 0)
        for key in (
            "mean_absolute_residual",
            "p95_absolute_residual",
            "max_absolute_residual",
        ):
            self.assertTrue(np.isfinite(refinement[key]))
            self.assertGreaterEqual(refinement[key], 0.0)
        self.assertEqual(
            report["outputs"]["refinement_alpha"],
            "chunk_007_refinement_alpha.png",
        )
        self.assertEqual(
            report["outputs"]["refinement_high_frequency"],
            "chunk_007_refinement_high_frequency.png",
        )

    def test_region_mode_writes_region_diagnostics_and_report(self):
        from nb_code import project_texture
        from nb_code.texture_projection.regions import FaceRegions, RegionSelection

        face_ids = np.full((4, 4), -1, dtype=np.int32)
        face_ids[1:3, 1:3] = 0
        positions = np.full((4, 4, 3), np.nan, dtype=np.float32)
        positions[1:3, 1:3] = [0.0, 0.0, 1.0]
        raster = UvRaster(face_ids, positions)
        regions = FaceRegions(
            np.array([0], dtype=np.int32),
            np.array([0.125], dtype=np.float64),
            np.array([1], dtype=np.int64),
            np.array([0.125], dtype=np.float64),
            sparse.csr_matrix((1, 1), dtype=np.uint8),
            np.array([False], dtype=bool),
        )
        selection = RegionSelection(
            np.array([0], dtype=np.int32),
            np.array([1.0], dtype=np.float64),
            np.array([2.0], dtype=np.float64),
        )
        arguments = self._arguments()
        arguments[0] = "bake-region-view"
        arguments.extend(
            [
                "--region-min-projected-component-area-ratio",
                "0.1",
                "--region-max-fallback-hole-area-ratio",
                "0.1",
            ]
        )

        with mock.patch.object(
            project_texture, "load_glb_scene", return_value=self.scene
        ), mock.patch.object(
            project_texture, "load_camera_bundle", return_value=self.bundle
        ), mock.patch.object(
            project_texture, "build_face_regions", return_value=regions
        ) as build_regions, mock.patch.object(
            project_texture,
            "region_view_assignments",
            return_value=(
                selection,
                np.array([0], dtype=np.int32),
                np.array([2.0], dtype=np.float32),
            ),
        ) as assign_regions, mock.patch.object(
            project_texture, "rasterize_uv_atlas", return_value=raster
        ):
            self.assertEqual(project_texture.main(arguments), 0)

        build_regions.assert_called_once()
        self.assertEqual(build_regions.call_args.args[2], 20.0)
        self.assertEqual(assign_regions.call_args.args[5], 0.60)
        expected = self._output_names() | {
            "chunk_007_region_ids.png",
            "chunk_007_region_camera.png",
            "chunk_007_assignment_regularization.png",
        }
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()}, expected
        )
        report = json.loads(
            (self.output_dir / "chunk_007_bake_report.json").read_text()
        )
        self.assertEqual(report["assignment_mode"], "region")
        self.assertEqual(report["region_selection"]["region_count"], 1)
        self.assertEqual(
            report["region_selection"]["selected_region_count"], 1
        )
        self.assertEqual(
            report["region_selection"]["rejected_region_count"], 0
        )
        self.assertEqual(
            set(report["standalone_diagnostics"].values()),
            {
                "chunk_007_region_ids.png",
                "chunk_007_region_camera.png",
                "chunk_007_assignment_regularization.png",
            },
        )
        regularization = report["region_assignment_regularization"]
        self.assertEqual(
            regularization["min_projected_component_area_ratio"], 0.1
        )
        self.assertEqual(
            regularization["max_fallback_hole_area_ratio"], 0.1
        )
        self.assertEqual(regularization["removed_face_count"], 0)
        self.assertEqual(regularization["filled_face_count"], 0)
        self.assertEqual(regularization["assigned_face_count_before"], 1)
        self.assertEqual(regularization["assigned_face_count_after"], 1)
        self.assertFalse(regularization["occlusion_revalidated"])
        self.assertIn("occlusion", regularization["limitation"])

    def test_core_input_change_during_bake_preserves_old_generation(self):
        from nb_code import project_texture

        old = self._seed_old_outputs()
        face_ids = np.full((4, 4), -1, dtype=np.int32)
        face_ids[1:3, 1:3] = 0
        positions = np.full((4, 4, 3), np.nan, dtype=np.float32)
        positions[1:3, 1:3] = [0.0, 0.0, 1.0]

        def mutate_scene(*args, **kwargs):
            (self.scene_dir / "scene.glb").write_bytes(b"changed scene")
            return UvRaster(face_ids, positions)

        with mock.patch.object(
            project_texture, "load_glb_scene", return_value=self.scene
        ), mock.patch.object(
            project_texture, "load_camera_bundle", return_value=self.bundle
        ), mock.patch.object(
            project_texture,
            "_quick_best_view_assignments_compact",
            return_value=(
                np.array([0], dtype=np.int32),
                np.array([2.0], dtype=np.float32),
            ),
        ), mock.patch.object(
            project_texture, "rasterize_uv_atlas", side_effect=mutate_scene
        ):
            with self.assertRaisesRegex(RuntimeError, "inputs changed"):
                project_texture.main(self._arguments())

        self._assert_old_outputs_unchanged(old)

    def test_camera_image_change_during_bake_preserves_old_generation(self):
        from nb_code import project_texture

        old = self._seed_old_outputs()
        face_ids = np.full((4, 4), -1, dtype=np.int32)
        face_ids[1:3, 1:3] = 0
        positions = np.full((4, 4, 3), np.nan, dtype=np.float32)
        positions[1:3, 1:3] = [0.0, 0.0, 1.0]

        def mutate_camera(*args, **kwargs):
            Image.new("RGB", (4, 4), (1, 2, 3)).save(self.camera_path)
            return UvRaster(face_ids, positions)

        with mock.patch.object(
            project_texture, "load_glb_scene", return_value=self.scene
        ), mock.patch.object(
            project_texture, "load_camera_bundle", return_value=self.bundle
        ), mock.patch.object(
            project_texture,
            "_quick_best_view_assignments_compact",
            return_value=(
                np.array([0], dtype=np.int32),
                np.array([2.0], dtype=np.float32),
            ),
        ), mock.patch.object(
            project_texture, "rasterize_uv_atlas", side_effect=mutate_camera
        ):
            with self.assertRaisesRegex(RuntimeError, "inputs changed"):
                project_texture.main(self._arguments())

        self._assert_old_outputs_unchanged(old)

    def test_glb_stage_failure_preserves_old_generation_and_cleans_stage(self):
        from nb_code import project_texture

        old = self._seed_old_outputs()
        face_ids = np.full((4, 4), -1, dtype=np.int32)
        face_ids[1:3, 1:3] = 0
        positions = np.full((4, 4, 3), np.nan, dtype=np.float32)
        positions[1:3, 1:3] = [0.0, 0.0, 1.0]

        with mock.patch.object(
            project_texture, "load_glb_scene", return_value=self.scene
        ), mock.patch.object(
            project_texture, "load_camera_bundle", return_value=self.bundle
        ), mock.patch.object(
            project_texture,
            "_quick_best_view_assignments_compact",
            return_value=(
                np.array([0], dtype=np.int32),
                np.array([2.0], dtype=np.float32),
            ),
        ), mock.patch.object(
            project_texture,
            "rasterize_uv_atlas",
            return_value=UvRaster(face_ids, positions),
        ), mock.patch.object(
            project_texture,
            "export_textured_part_glb",
            side_effect=RuntimeError("GLB stage failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "GLB stage failed"):
                project_texture.main(self._arguments())

        self._assert_old_outputs_unchanged(old)

    def test_report_stage_failure_preserves_old_generation_and_cleans_stage(self):
        from nb_code import project_texture

        old = self._seed_old_outputs()
        face_ids = np.full((4, 4), -1, dtype=np.int32)
        face_ids[1:3, 1:3] = 0
        positions = np.full((4, 4, 3), np.nan, dtype=np.float32)
        positions[1:3, 1:3] = [0.0, 0.0, 1.0]

        with mock.patch.object(
            project_texture, "load_glb_scene", return_value=self.scene
        ), mock.patch.object(
            project_texture, "load_camera_bundle", return_value=self.bundle
        ), mock.patch.object(
            project_texture,
            "_quick_best_view_assignments_compact",
            return_value=(
                np.array([0], dtype=np.int32),
                np.array([2.0], dtype=np.float32),
            ),
        ), mock.patch.object(
            project_texture,
            "rasterize_uv_atlas",
            return_value=UvRaster(face_ids, positions),
        ), mock.patch.object(
            project_texture,
            "write_json_atomic",
            side_effect=RuntimeError("report stage failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "report stage failed"):
                project_texture.main(self._arguments())

        self._assert_old_outputs_unchanged(old)

    @unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
    def test_cuda_command_runs_real_visibility_uv_bake_and_export(self):
        from nb_code import project_texture

        image_path = self.scene_dir / "cuda-camera.png"
        pixels = np.zeros((32, 32, 3), dtype=np.uint8)
        pixels[:, 16:] = [240, 120, 30]
        Image.fromarray(pixels, mode="RGB").save(image_path)
        texture = Image.new("RGBA", (8, 8), (10, 20, 30, 255))
        part = GeometryPart(
            name="chunk_007",
            vertices_world=np.array(
                [[-0.5, -0.5, 2.0], [0.5, -0.5, 2.0], [0.0, 0.5, 2.0]],
                dtype=np.float64,
            ),
            faces=np.array([[0, 1, 2]], dtype=np.int64),
            normals_world=np.tile([[0.0, 0.0, 1.0]], (3, 1)),
            uv=np.array([[0.0, 1.0], [1.0, 1.0], [0.5, 0.0]]),
            material=PBRMaterial(name="cuda-fixture", baseColorTexture=texture),
            base_color=texture,
            vertex_offset=0,
            face_offset=0,
        )
        scene = LoadedScene(
            self.scene_dir / "scene.glb",
            trimesh.Scene(),
            (part,),
            3,
            1,
        )
        bundle = CameraBundle(
            (
                Camera(
                    0,
                    image_path,
                    np.array(
                        [[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]
                    ),
                    np.eye(4),
                    32,
                    32,
                ),
            ),
            np.eye(4),
        )
        arguments = self._arguments(
            "--visibility-size",
            "32",
            "--atlas-size",
            "16",
            "--sample-chunk",
            "64",
            "--device",
            "cuda",
        )

        with mock.patch.object(
            project_texture, "load_glb_scene", return_value=scene
        ), mock.patch.object(
            project_texture, "load_camera_bundle", return_value=bundle
        ):
            result = project_texture.main(arguments)

        self.assertEqual(result, 0)
        self.assertEqual(
            {path.name for path in self.output_dir.iterdir()},
            self._output_names(),
        )
        with Image.open(
            self.output_dir / "chunk_007_best_view_atlas.png"
        ) as image:
            self.assertEqual(image.size, (16, 16))
            self.assertGreater(np.asarray(image)[..., 0].max(), 10)
        with Image.open(
            self.output_dir / "chunk_007_source_camera.png"
        ) as image:
            self.assertEqual(image.size, (16, 16))
            self.assertGreater(np.asarray(image)[..., 3].max(), 0)
        reloaded = trimesh.load(
            self.output_dir / "chunk_007_best_view_textured.glb",
            force="scene",
            process=False,
        )
        self.assertEqual(len(reloaded.geometry), 1)
        report = json.loads(
            (self.output_dir / "chunk_007_bake_report.json").read_text()
        )
        self.assertGreater(report["observed_faces"]["count"], 0)
        self.assertGreater(report["atlas_covered_texels"]["count"], 0)
        provenance = report["covered_texel_provenance"]
        self.assertGreater(provenance["direct_projected"]["count"], 0)
        self.assertEqual(
            sum(item["count"] for item in provenance.values()),
            report["atlas_covered_texels"]["count"],
        )
        self.assertEqual(report["inputs"]["camera_images"]["file_count"], 1)
        self.assertGreater(report["cuda_peak_allocated_bytes"], 0)

    def test_releases_scene_geometry_and_diagnostic_before_glb_export(self):
        from nb_code import project_texture

        references = {}
        checked = []
        face_ids = np.full((4, 4), -1, dtype=np.int32)
        face_ids[1:3, 1:3] = 0
        positions = np.full((4, 4, 3), np.nan, dtype=np.float32)
        positions[1:3, 1:3] = [0.0, 0.0, 1.0]
        real_write_png = project_texture.write_png_atomic
        real_export = project_texture.export_textured_part_glb

        def load_scene(_path):
            loaded = LoadedScene(
                self.scene.source_path,
                trimesh.Scene(),
                (self.part,),
                3,
                1,
            )
            references["loaded_scene"] = weakref.ref(loaded)
            return loaded

        def load_bundle(_cameras, _transforms):
            return self.bundle

        def assign(vertices, faces, *_args):
            references["projection_vertices"] = weakref.ref(vertices)
            references["compact_faces"] = weakref.ref(faces)
            return (
                np.array([0], dtype=np.int32),
                np.array([2.0], dtype=np.float32),
            )

        def rasterize(*_args, **_kwargs):
            return UvRaster(face_ids.copy(), positions.copy())

        def write_png(path, array):
            if Path(path).name.endswith("_source_camera.png"):
                references["diagnostic"] = weakref.ref(array)
            real_write_png(path, array)

        def export(path, parts, atlas):
            gc.collect()
            for name in (
                "loaded_scene",
                "projection_vertices",
                "compact_faces",
                "diagnostic",
            ):
                self.assertIsNone(references[name](), name)
            checked.append(True)
            real_export(path, parts, atlas)

        with mock.patch.object(
            project_texture, "load_glb_scene", new=load_scene
        ), mock.patch.object(
            project_texture, "load_camera_bundle", new=load_bundle
        ), mock.patch.object(
            project_texture,
            "_quick_best_view_assignments_compact",
            new=assign,
        ), mock.patch.object(
            project_texture, "rasterize_uv_atlas", new=rasterize
        ), mock.patch.object(
            project_texture, "write_png_atomic", new=write_png
        ), mock.patch.object(
            project_texture, "export_textured_part_glb", new=export
        ):
            self.assertEqual(project_texture.main(self._arguments()), 0)

        self.assertEqual(checked, [True])


class UvRasterValidationTests(unittest.TestCase):
    def setUp(self):
        self.uv = np.array([[0, 1], [1, 1], [0, 0]], dtype=np.float32)
        self.faces = np.array([[0, 1, 2]], dtype=np.int32)
        self.vertices = np.array(
            [[10, 0, 0], [20, 0, 0], [10, 10, 0]], dtype=np.float32
        )

    def _call(self, **overrides):
        arguments = {
            "uv": self.uv,
            "faces": self.faces,
            "vertices_world": self.vertices,
            "resolution": (8, 8),
            "device": "cpu",
        }
        arguments.update(overrides)
        return rasterize_uv_atlas(**arguments)

    def test_uv_raster_is_immutable(self):
        raster = UvRaster(
            face_ids=np.full((1, 1), -1, dtype=np.int32),
            positions_world=np.full((1, 1, 3), np.nan, dtype=np.float32),
        )

        with self.assertRaises(FrozenInstanceError):
            raster.face_ids = np.zeros((1, 1), dtype=np.int32)
        with self.assertRaises(ValueError):
            raster.face_ids[0, 0] = 0
        with self.assertRaises(ValueError):
            raster.positions_world[0, 0, 0] = 0.0

    def test_rejects_wrong_shapes(self):
        cases = (
            {"uv": np.zeros((3, 3), dtype=np.float32)},
            {"faces": np.zeros((1, 4), dtype=np.int32)},
            {"vertices_world": np.zeros((3, 2), dtype=np.float32)},
            {
                "uv": np.zeros((4, 2), dtype=np.float32),
                "vertices_world": np.zeros((3, 3), dtype=np.float32),
            },
        )
        for overrides in cases:
            with self.subTest(overrides=tuple(overrides)):
                with self.assertRaisesRegex(ValueError, "shape|vertex count"):
                    self._call(**overrides)

    def test_rejects_wrong_dtypes(self):
        cases = (
            {"uv": self.uv.astype(np.float64)},
            {"faces": self.faces.astype(np.int64)},
            {"vertices_world": self.vertices.astype(np.float64)},
        )
        for overrides in cases:
            with self.subTest(overrides=tuple(overrides)):
                with self.assertRaisesRegex(ValueError, "dtype"):
                    self._call(**overrides)

    def test_rejects_nonfinite_uv_and_vertices(self):
        uv = self.uv.copy()
        uv[0, 0] = np.nan
        vertices = self.vertices.copy()
        vertices[0, 0] = np.inf
        for overrides in ({"uv": uv}, {"vertices_world": vertices}):
            with self.subTest(overrides=tuple(overrides)):
                with self.assertRaisesRegex(ValueError, "finite"):
                    self._call(**overrides)

    def test_rejects_uv_outside_unit_interval(self):
        for value in (-0.01, 1.01):
            uv = self.uv.copy()
            uv[0, 0] = value
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
                    self._call(uv=uv)

    def test_rejects_invalid_face_indices(self):
        for faces in (
            np.array([[-1, 1, 2]], dtype=np.int32),
            np.array([[0, 1, 3]], dtype=np.int32),
        ):
            with self.subTest(faces=faces.tolist()):
                with self.assertRaisesRegex(ValueError, "indices"):
                    self._call(faces=faces)

    def test_rejects_invalid_resolution_including_bool_dimensions(self):
        for resolution in (
            8,
            (8,),
            (0, 8),
            (8, -1),
            (8.0, 8),
            (True, 8),
            (8, np.bool_(False)),
        ):
            with self.subTest(resolution=resolution):
                with self.assertRaisesRegex(ValueError, "resolution"):
                    self._call(resolution=resolution)

    def test_empty_faces_return_background_without_cuda(self):
        raster = self._call(faces=np.empty((0, 3), dtype=np.int32))

        self.assertEqual(raster.face_ids.dtype, np.int32)
        self.assertEqual(raster.positions_world.dtype, np.float32)
        self.assertTrue(raster.face_ids.flags.owndata)
        self.assertTrue(raster.positions_world.flags.owndata)
        self.assertFalse(raster.face_ids.flags.writeable)
        self.assertFalse(raster.positions_world.flags.writeable)
        self.assertFalse(np.shares_memory(raster.face_ids, self.faces))
        self.assertFalse(
            np.shares_memory(raster.positions_world, self.vertices)
        )
        self.assertTrue(np.all(raster.face_ids == -1))
        self.assertTrue(np.isnan(raster.positions_world).all())

    def test_empty_faces_still_validate_other_inputs(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            self._call(
                uv=np.array([[np.nan, 0]], dtype=np.float32),
                faces=np.empty((0, 3), dtype=np.int32),
                vertices_world=np.zeros((1, 3), dtype=np.float32),
            )


class BakedAtlasTests(unittest.TestCase):
    @staticmethod
    def _valid_baked_atlas():
        return atlas_module.BakedAtlas(
            np.arange(24, dtype=np.uint8).reshape(2, 3, 4),
            np.array([[True, False, False], [False, True, False]]),
            np.array([[2, -1, -1], [-1, 4, -1]], dtype=np.int32),
            np.array(
                [[0.5, 0.0, 0.0], [0.0, 1.25, 0.0]], dtype=np.float32
            ),
        )

    def test_copy_and_deepcopy_return_same_immutable_value(self):
        baked = self._valid_baked_atlas()

        self.assertIs(copy.copy(baked), baked)
        self.assertIs(copy.deepcopy(baked), baked)

    def test_pickle_roundtrip_revalidates_and_stays_irreversibly_read_only(self):
        baked = self._valid_baked_atlas()

        reducer = baked.__reduce__()
        restored = pickle.loads(pickle.dumps(baked))

        self.assertIs(reducer[0], atlas_module.BakedAtlas)
        for original, result in zip(
            (
                baked.atlas_rgba,
                baked.projected_mask,
                baked.source_camera,
                baked.confidence,
            ),
            (
                restored.atlas_rgba,
                restored.projected_mask,
                restored.source_camera,
                restored.confidence,
            ),
        ):
            np.testing.assert_array_equal(result, original)
            self.assertFalse(result.flags.writeable)
            with self.assertRaises(ValueError):
                result.setflags(write=True)

    def test_public_constructor_has_no_owned_array_bypass(self):
        self.assertNotIn(
            "_adopt_token",
            inspect.signature(atlas_module.BakedAtlas).parameters,
        )

    def test_snapshots_arrays_as_owned_read_only_data(self):
        atlas = np.arange(24, dtype=np.uint8).reshape(2, 3, 4).copy()
        mask = np.array([[True, False, False], [False, True, False]])
        source = np.array([[2, -1, -1], [-1, 4, -1]], dtype=np.int32)
        confidence = np.array(
            [[0.5, 0.0, 0.0], [0.0, 1.25, 0.0]], dtype=np.float32
        )
        inputs = tuple(item.copy() for item in (atlas, mask, source, confidence))

        baked = atlas_module.BakedAtlas(atlas, mask, source, confidence)

        for stored, caller in zip(
            (
                baked.atlas_rgba,
                baked.projected_mask,
                baked.source_camera,
                baked.confidence,
            ),
            (atlas, mask, source, confidence),
        ):
            self.assertFalse(stored.flags.writeable)
            self.assertFalse(np.shares_memory(stored, caller))
        atlas[:] = 0
        mask[:] = False
        source[:] = -1
        confidence[:] = 0
        for stored, expected in zip(
            (
                baked.atlas_rgba,
                baked.projected_mask,
                baked.source_camera,
                baked.confidence,
            ),
            inputs,
        ):
            np.testing.assert_array_equal(stored, expected)
        with self.assertRaises(FrozenInstanceError):
            baked.confidence = np.zeros((2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            baked.atlas_rgba[0, 0, 0] = 0
        for stored in (
            baked.atlas_rgba,
            baked.projected_mask,
            baked.source_camera,
            baked.confidence,
        ):
            with self.assertRaises(ValueError):
                stored.setflags(write=True)

    def test_internal_adoption_bypass_is_unavailable(self):
        self.assertFalse(hasattr(atlas_module, "_BAKED_ATLAS_ADOPT_TOKEN"))
        self.assertFalse(hasattr(atlas_module, "_baked_atlas_from_owned"))
        self.assertFalse(hasattr(atlas_module, "_initialize_baked_atlas"))

    def test_rejects_inconsistent_shapes_dtypes_and_semantics(self):
        atlas = np.zeros((2, 3, 4), dtype=np.uint8)
        mask = np.zeros((2, 3), dtype=bool)
        source = np.full((2, 3), -1, dtype=np.int32)
        confidence = np.zeros((2, 3), dtype=np.float32)
        cases = (
            (atlas[..., :3], mask, source, confidence),
            (atlas, mask[:, :2], source, confidence),
            (atlas.astype(np.float32), mask, source, confidence),
            (atlas, mask.astype(np.uint8), source, confidence),
            (atlas, mask, source.astype(np.int64), confidence),
            (atlas, mask, source, confidence.astype(np.float64)),
        )
        for values in cases:
            with self.subTest(shapes=tuple(value.shape for value in values)):
                with self.assertRaises(ValueError):
                    atlas_module.BakedAtlas(*values)

        invalid_semantics = (
            (
                np.array([[True, False, False], [False, False, False]]),
                source,
                confidence,
            ),
            (mask, np.zeros((2, 3), dtype=np.int32), confidence),
            (mask, source, np.full((2, 3), -1.0, dtype=np.float32)),
            (mask, source, np.full((2, 3), np.nan, dtype=np.float32)),
        )
        for bad_mask, bad_source, bad_confidence in invalid_semantics:
            with self.subTest():
                with self.assertRaises(ValueError):
                    atlas_module.BakedAtlas(
                        atlas, bad_mask, bad_source, bad_confidence
                    )


class BestViewAtlasBakeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        yy, xx = np.mgrid[:4, :4]
        image_a = np.stack(
            (40 + 10 * xx, 10 + 20 * yy, np.full_like(xx, 5)), axis=-1
        ).astype(np.uint8)
        image_b = np.stack(
            (np.full_like(xx, 7), 80 + 10 * xx, 20 + 20 * yy), axis=-1
        ).astype(np.uint8)
        path_a = root / "camera-3.png"
        path_b = root / "camera-7.png"
        Image.fromarray(image_a, mode="RGB").save(path_a)
        Image.fromarray(image_b, mode="RGB").save(path_b)
        intrinsics = np.array(
            [[0.25, 0.0, 0.5], [0.0, 0.25, 0.5], [0.0, 0.0, 1.0]]
        )
        self.camera_a = Camera(3, path_a, intrinsics, np.eye(4), 4, 4)
        self.camera_b = Camera(7, path_b, intrinsics, np.eye(4), 4, 4)
        self.bundle = CameraBundle(
            (self.camera_a, self.camera_b), np.eye(4)
        )
        face_ids = np.full((8, 8), -1, dtype=np.int32)
        face_ids[1:3, 1:3] = 0
        face_ids[5:7, 5:7] = 1
        positions = np.full((8, 8, 3), np.nan, dtype=np.float32)
        positions[1:3, 1:3] = np.array([-1.0, -1.0, 1.0], np.float32)
        positions[5:7, 5:7] = np.array([0.0, 0.0, 1.0], np.float32)
        self.raster = UvRaster(face_ids.copy(), positions.copy())
        self.face_camera = np.array([3, 7], dtype=np.int32)
        self.face_score = np.array([0.25, 0.75], dtype=np.float32)
        self.original = np.arange(8 * 8 * 4, dtype=np.uint8).reshape(8, 8, 4)

    def tearDown(self):
        self.temporary.cleanup()

    def _bake(self, **overrides):
        arguments = {
            "raster": self.raster,
            "face_camera": self.face_camera,
            "face_score": self.face_score,
            "original_atlas": self.original,
            "bundle": self.bundle,
            "sample_chunk": 1_000_000,
        }
        arguments.update(overrides)
        return atlas_module.bake_best_view_atlas(**arguments)

    def test_two_cameras_contribute_and_fallback_rgba_is_preserved(self):
        baked = self._bake(sample_chunk=3)

        expected_mask = self.raster.face_ids >= 0
        np.testing.assert_array_equal(baked.projected_mask, expected_mask)
        np.testing.assert_array_equal(
            baked.source_camera[1:3, 1:3], np.full((2, 2), 3, np.int32)
        )
        np.testing.assert_array_equal(
            baked.source_camera[5:7, 5:7], np.full((2, 2), 7, np.int32)
        )
        np.testing.assert_array_equal(
            baked.confidence[1:3, 1:3], np.full((2, 2), 0.25, np.float32)
        )
        np.testing.assert_array_equal(
            baked.confidence[5:7, 5:7], np.full((2, 2), 0.75, np.float32)
        )
        np.testing.assert_array_equal(
            baked.atlas_rgba[1:3, 1:3, :3],
            np.broadcast_to([50, 30, 5], (2, 2, 3)),
        )
        np.testing.assert_array_equal(
            baked.atlas_rgba[5:7, 5:7, :3],
            np.broadcast_to([7, 100, 60], (2, 2, 3)),
        )
        np.testing.assert_array_equal(
            baked.atlas_rgba[..., 3], self.original[..., 3]
        )
        np.testing.assert_array_equal(
            baked.atlas_rgba[~expected_mask], self.original[~expected_mask]
        )
        np.testing.assert_array_equal(
            baked.source_camera[~expected_mask], -1
        )
        np.testing.assert_array_equal(baked.confidence[~expected_mask], 0.0)

    def test_sample_chunk_one_is_equivalent_and_inputs_are_unchanged(self):
        face_ids_before = self.raster.face_ids.copy()
        positions_before = self.raster.positions_world.copy()
        camera_before = self.face_camera.copy()
        score_before = self.face_score.copy()
        original_before = self.original.copy()

        chunked = self._bake(sample_chunk=1)
        default = self._bake()

        for output in (
            chunked.atlas_rgba,
            chunked.projected_mask,
            chunked.source_camera,
            chunked.confidence,
        ):
            self.assertFalse(output.flags.writeable)
        for left, right in zip(
            (
                chunked.atlas_rgba,
                chunked.projected_mask,
                chunked.source_camera,
                chunked.confidence,
            ),
            (
                default.atlas_rgba,
                default.projected_mask,
                default.source_camera,
                default.confidence,
            ),
        ):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(self.raster.face_ids, face_ids_before)
        np.testing.assert_allclose(
            self.raster.positions_world, positions_before, equal_nan=True
        )
        np.testing.assert_array_equal(self.face_camera, camera_before)
        np.testing.assert_array_equal(self.face_score, score_before)
        np.testing.assert_array_equal(self.original, original_before)
        self.assertFalse(np.shares_memory(chunked.atlas_rgba, self.original))

    def test_grouping_and_projection_batches_are_bounded_by_sample_chunk(self):
        self.assertTrue(hasattr(atlas_module, "_camera_candidate_offsets"))
        size = 32
        face_ids = np.zeros((size, size), dtype=np.int32)
        positions = np.empty((size, size, 3), dtype=np.float32)
        positions[:] = [-1.0, -1.0, 1.0]
        raster = UvRaster(face_ids, positions)
        original = np.zeros((size, size, 4), dtype=np.uint8)
        projection_batch_sizes = []
        original_project = atlas_module.project_world_points
        original_isin = np.isin
        original_group = atlas_module._camera_candidate_offsets

        def recording_project(points, camera, world_to_chunk0):
            projection_batch_sizes.append(len(points))
            return original_project(points, camera, world_to_chunk0)

        with mock.patch.object(
            atlas_module, "project_world_points", side_effect=recording_project
        ), mock.patch.object(
            atlas_module, "_camera_candidate_offsets", wraps=original_group
        ) as grouping, mock.patch.object(
            atlas_module.np, "isin", wraps=original_isin
        ) as isin:
            atlas_module.bake_best_view_atlas(
                raster,
                np.array([3], dtype=np.int32),
                np.array([1.0], dtype=np.float32),
                original,
                CameraBundle((self.camera_a,), np.eye(4)),
                sample_chunk=17,
            )

        isin.assert_not_called()
        self.assertGreater(len(grouping.call_args_list), 1)
        self.assertTrue(
            all(len(call.args[0]) <= 17 for call in grouping.call_args_list)
        )
        self.assertGreater(len(projection_batch_sizes), 1)
        self.assertLessEqual(max(projection_batch_sizes), 17)

    def test_invalid_projection_preserves_fallback_and_requires_one_success(self):
        positions = self.raster.positions_world.copy()
        positions[1:3, 1:3, 2] = -1.0
        positions[5:7, 5:7, 0] = 10.0
        invalid = UvRaster(self.raster.face_ids.copy(), positions)

        with self.assertRaisesRegex(ValueError, "zero projected texels"):
            self._bake(raster=invalid)

    def test_partial_invalid_projection_only_marks_successes(self):
        positions = self.raster.positions_world.copy()
        positions[1, 1, 2] = -1.0
        positions[5, 5, 0] = 10.0
        raster = UvRaster(self.raster.face_ids.copy(), positions)

        baked = self._bake(raster=raster)

        for row, column in ((1, 1), (5, 5)):
            self.assertFalse(baked.projected_mask[row, column])
            self.assertEqual(baked.source_camera[row, column], -1)
            self.assertEqual(baked.confidence[row, column], 0.0)
            np.testing.assert_array_equal(
                baked.atlas_rgba[row, column], self.original[row, column]
            )

    def test_rejects_unknown_camera_and_zero_or_unassigned_faces(self):
        with self.assertRaisesRegex(ValueError, "unknown camera"):
            self._bake(face_camera=np.array([3, 99], dtype=np.int32))
        for face_camera, face_score in (
            (np.array([-1, -1], np.int32), self.face_score),
            (self.face_camera, np.zeros(2, np.float32)),
        ):
            with self.subTest(face_camera=face_camera.tolist()):
                with self.assertRaisesRegex(ValueError, "zero projected texels"):
                    self._bake(face_camera=face_camera, face_score=face_score)

    def test_many_unknown_camera_ids_fail_in_first_bounded_block(self):
        face_camera = np.arange(100, 1124, dtype=np.int32)
        face_score = np.ones(face_camera.shape, dtype=np.float32)
        original_unique = np.unique

        with mock.patch.object(
            atlas_module.np, "unique", wraps=original_unique
        ) as unique:
            with self.assertRaises(ValueError) as context:
                self._bake(
                    face_camera=face_camera,
                    face_score=face_score,
                    sample_chunk=17,
                )

        message = str(context.exception)
        self.assertIn("17 unknown camera IDs", message)
        self.assertIn("[100, 101, 102, 103, 104]", message)
        self.assertNotIn("1123", message)
        self.assertLess(len(message), 200)
        self.assertLessEqual(unique.call_count, 2)
        self.assertTrue(
            all(
                np.asarray(call.args[0]).size <= 17
                for call in unique.call_args_list
            )
        )

    def test_rejects_invalid_raster_face_ids(self):
        for invalid_id in (-2, 2):
            face_ids = self.raster.face_ids.copy()
            face_ids[0, 0] = invalid_id
            raster = UvRaster(face_ids, self.raster.positions_world.copy())
            with self.subTest(invalid_id=invalid_id):
                with self.assertRaisesRegex(ValueError, "face IDs"):
                    self._bake(raster=raster)

    def test_rejects_malformed_raster_arrays(self):
        bad_face_ids = UvRaster(
            self.raster.face_ids.astype(np.int64),
            self.raster.positions_world.copy(),
        )
        bad_positions_dtype = UvRaster(
            self.raster.face_ids.copy(),
            self.raster.positions_world.astype(np.float64),
        )
        bad_positions_shape = UvRaster(
            self.raster.face_ids.copy(),
            np.zeros((8, 8, 2), dtype=np.float32),
        )
        for raster in (bad_face_ids, bad_positions_dtype, bad_positions_shape):
            with self.subTest(
                face_dtype=raster.face_ids.dtype,
                positions_shape=raster.positions_world.shape,
                positions_dtype=raster.positions_world.dtype,
            ):
                with self.assertRaisesRegex(ValueError, "raster"):
                    self._bake(raster=raster)

    def test_rejects_face_array_shapes_dtypes_and_scores(self):
        cases = (
            {"face_camera": self.face_camera.reshape(1, 2)},
            {"face_score": self.face_score.reshape(1, 2)},
            {"face_camera": self.face_camera.astype(np.int64)},
            {"face_score": self.face_score.astype(np.float64)},
            {"face_camera": np.array([3], dtype=np.int32)},
            {"face_camera": np.array([3, -2], dtype=np.int32)},
            {"face_score": np.array([0.25, -0.1], dtype=np.float32)},
            {"face_score": np.array([0.25, np.nan], dtype=np.float32)},
            {"face_score": np.array([0.25, np.inf], dtype=np.float32)},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self._bake(**overrides)

    def test_rejects_bad_original_atlas_and_sample_chunk(self):
        atlases = (
            self.original[..., :3],
            self.original.astype(np.float32),
            self.original[:7],
        )
        for atlas in atlases:
            with self.subTest(shape=atlas.shape, dtype=atlas.dtype):
                with self.assertRaisesRegex(ValueError, "original_atlas"):
                    self._bake(original_atlas=atlas)
        for chunk in (0, -1, 1.0, True, np.bool_(False)):
            with self.subTest(chunk=chunk):
                with self.assertRaisesRegex(ValueError, "sample_chunk"):
                    self._bake(sample_chunk=chunk)

    def test_rejects_camera_metadata_image_dimension_mismatch(self):
        mismatched = Camera(
            3,
            self.camera_a.image_path,
            self.camera_a.intrinsics_norm,
            self.camera_a.extrinsics_c0,
            5,
            4,
        )
        bundle = CameraBundle((mismatched, self.camera_b), np.eye(4))

        with self.assertRaisesRegex(ValueError, "dimensions"):
            self._bake(bundle=bundle)


class AtlasPaddingTests(unittest.TestCase):
    def setUp(self):
        yy, xx = np.mgrid[:7, :7]
        self.atlas = np.stack(
            (
                10 + yy,
                20 + xx,
                30 + yy + xx,
                40 + 3 * yy + xx,
            ),
            axis=-1,
        ).astype(np.uint8)
        self.projected = np.zeros((7, 7), dtype=bool)
        self.projected[3, 3] = True
        self.atlas[3, 3, :3] = [255, 0, 0]
        self.coverage = np.zeros((7, 7), dtype=bool)
        self.coverage[1:6, 1:6] = True

    def test_radius_two_fills_exact_covered_euclidean_neighborhood(self):
        atlas_before = self.atlas.copy()
        projected_before = self.projected.copy()
        coverage_before = self.coverage.copy()

        result = atlas_module.pad_projected_texels(
            self.atlas, self.projected, self.coverage, 2
        )

        yy, xx = np.mgrid[:7, :7]
        fill = (
            self.coverage
            & ~self.projected
            & ((yy - 3) ** 2 + (xx - 3) ** 2 <= 4)
        )
        expected = atlas_before.copy()
        expected[fill, :3] = [255, 0, 0]
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(result[..., 3], atlas_before[..., 3])
        np.testing.assert_array_equal(
            result[self.projected], atlas_before[self.projected]
        )
        np.testing.assert_array_equal(
            result[~self.coverage], atlas_before[~self.coverage]
        )
        self.assertTrue(result.flags.owndata)
        self.assertFalse(np.shares_memory(result, self.atlas))
        np.testing.assert_array_equal(self.atlas, atlas_before)
        np.testing.assert_array_equal(self.projected, projected_before)
        np.testing.assert_array_equal(self.coverage, coverage_before)

    def test_fill_mask_tracks_padding_when_rgb_matches_original(self):
        atlas = np.full((5, 5, 4), [80, 90, 100, 255], dtype=np.uint8)
        projected = np.zeros((5, 5), dtype=bool)
        projected[2, 2] = True
        coverage = np.ones((5, 5), dtype=bool)

        result, fill_mask = atlas_module.pad_projected_texels(
            atlas,
            projected,
            coverage,
            1,
            return_fill_mask=True,
        )

        np.testing.assert_array_equal(result, atlas)
        expected = np.zeros((5, 5), dtype=bool)
        expected[1:4, 2] = True
        expected[2, 1:4] = True
        expected[2, 2] = False
        np.testing.assert_array_equal(fill_mask, expected)
        self.assertFalse(np.any(fill_mask & projected))
        self.assertFalse(np.any(fill_mask & ~coverage))
        self.assertTrue(fill_mask.flags.owndata)

    def test_zero_radius_returns_empty_fill_provenance(self):
        result, fill_mask = atlas_module.pad_projected_texels(
            self.atlas,
            np.zeros_like(self.projected),
            self.coverage,
            0,
            return_fill_mask=True,
        )

        np.testing.assert_array_equal(result, self.atlas)
        self.assertFalse(fill_mask.any())
        self.assertEqual(fill_mask.dtype, np.dtype(bool))
        self.assertTrue(fill_mask.flags.owndata)

    def test_zero_radius_returns_owned_exact_copy_without_projected_texels(self):
        no_projected = np.zeros_like(self.projected)

        result = atlas_module.pad_projected_texels(
            self.atlas, no_projected, self.coverage, 0
        )

        np.testing.assert_array_equal(result, self.atlas)
        self.assertTrue(result.flags.owndata)
        self.assertFalse(np.shares_memory(result, self.atlas))

    def test_positive_radius_rejects_no_projected_texels(self):
        with self.assertRaisesRegex(ValueError, "projected texel"):
            atlas_module.pad_projected_texels(
                self.atlas,
                np.zeros_like(self.projected),
                self.coverage,
                1,
            )

    def test_rejects_invalid_arrays_and_padding_values(self):
        cases = (
            (self.atlas.astype(np.float32), self.projected, self.coverage, 1),
            (self.atlas[..., :3], self.projected, self.coverage, 1),
            (self.atlas, self.projected.astype(np.uint8), self.coverage, 1),
            (self.atlas, self.projected, self.coverage.astype(np.uint8), 1),
            (self.atlas, self.projected[:6], self.coverage, 1),
            (self.atlas, self.projected, self.coverage[:6], 1),
            (self.atlas, self.projected, self.coverage, -1),
            (self.atlas, self.projected, self.coverage, 1.0),
            (self.atlas, self.projected, self.coverage, True),
            (self.atlas, self.projected, self.coverage, np.bool_(False)),
        )
        for atlas, projected, coverage, padding in cases:
            with self.subTest(
                atlas_shape=atlas.shape,
                projected_shape=projected.shape,
                coverage_shape=coverage.shape,
                padding=padding,
            ):
                with self.assertRaises(ValueError):
                    atlas_module.pad_projected_texels(
                        atlas, projected, coverage, padding
                    )

    @staticmethod
    def _full_edt_reference(atlas, projected, coverage, padding):
        expected = atlas.copy()
        distances, nearest = atlas_module.distance_transform_edt(
            ~projected, return_indices=True
        )
        fill = coverage & ~projected & (distances <= padding)
        expected[fill, :3] = atlas[
            nearest[0][fill], nearest[1][fill], :3
        ]
        return expected

    def test_tiled_padding_matches_full_edt_for_randomized_masks(self):
        random = np.random.default_rng(20260714)
        with mock.patch.object(atlas_module, "_PADDING_CORE_TILE", 8):
            for case in range(12):
                atlas = random.integers(
                    0, 256, size=(23, 19, 4), dtype=np.uint8
                )
                projected = random.random((23, 19)) < 0.08
                projected[case % 23, (case * 7) % 19] = True
                coverage = random.random((23, 19)) < 0.75
                padding = 1 + case % 4

                expected = self._full_edt_reference(
                    atlas, projected, coverage, padding
                )
                actual = atlas_module.pad_projected_texels(
                    atlas, projected, coverage, padding
                )

                np.testing.assert_array_equal(actual, expected)

    def test_tiled_padding_matches_full_edt_at_edges_and_tile_boundaries(self):
        projected_cases = []
        for points in (
            ((0, 0),),
            ((16, 18),),
            ((7, 7), (8, 8)),
            ((0, 18), (16, 0), (8, 9)),
        ):
            projected = np.zeros((17, 19), dtype=bool)
            for point in points:
                projected[point] = True
            projected_cases.append(projected)
        atlas = np.arange(17 * 19 * 4, dtype=np.uint16)
        atlas = (atlas % 256).astype(np.uint8).reshape(17, 19, 4)
        coverage = np.ones((17, 19), dtype=bool)

        with mock.patch.object(atlas_module, "_PADDING_CORE_TILE", 8):
            for padding in (1, 2, 4):
                for projected in projected_cases:
                    with self.subTest(
                        padding=padding,
                        projected=np.argwhere(projected).tolist(),
                    ):
                        expected = self._full_edt_reference(
                            atlas, projected, coverage, padding
                        )
                        actual = atlas_module.pad_projected_texels(
                            atlas, projected, coverage, padding
                        )
                        np.testing.assert_array_equal(actual, expected)

    def test_edt_inputs_are_bounded_by_core_tile_plus_halo(self):
        tile = 16
        padding = 3
        shape = (45, 41)
        atlas = np.zeros(shape + (4,), dtype=np.uint8)
        projected = np.zeros(shape, dtype=bool)
        projected[::8, ::8] = True
        coverage = np.ones(shape, dtype=bool)
        input_shapes = []
        original_edt = atlas_module.distance_transform_edt

        def recording_edt(array, *args, **kwargs):
            input_shapes.append(array.shape)
            return original_edt(array, *args, **kwargs)

        with mock.patch.object(
            atlas_module, "_PADDING_CORE_TILE", tile
        ), mock.patch.object(
            atlas_module,
            "distance_transform_edt",
            side_effect=recording_edt,
        ):
            atlas_module.pad_projected_texels(
                atlas, projected, coverage, padding
            )

        self.assertGreater(len(input_shapes), 1)
        self.assertLessEqual(
            max(height * width for height, width in input_shapes),
            (tile + 2 * padding) ** 2,
        )


class TextureGutterPaddingTests(unittest.TestCase):
    @staticmethod
    def _reference(atlas, coverage, padding):
        expected = atlas.copy()
        distances, nearest = atlas_module.distance_transform_edt(
            ~coverage, return_indices=True
        )
        fill = ~coverage & (distances <= padding)
        expected[fill, :3] = atlas[
            nearest[0][fill], nearest[1][fill], :3
        ]
        return expected, fill

    def test_fills_only_uncovered_gutter_and_preserves_alpha(self):
        yy, xx = np.mgrid[:7, :7]
        atlas = np.stack(
            (10 + yy, 20 + xx, 30 + yy + xx, 40 + yy * 3 + xx), axis=-1
        ).astype(np.uint8)
        coverage = np.zeros((7, 7), dtype=bool)
        coverage[2:5, 2:5] = True
        atlas[coverage, :3] = [200, 100, 50]
        before = atlas.copy()

        result, fill = atlas_module.pad_texture_gutters(
            atlas, coverage, 1, return_fill_mask=True
        )

        expected, expected_fill = self._reference(before, coverage, 1)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(fill, expected_fill)
        np.testing.assert_array_equal(result[coverage], before[coverage])
        np.testing.assert_array_equal(result[..., 3], before[..., 3])
        np.testing.assert_array_equal(atlas, before)
        self.assertTrue(result.flags.owndata)
        self.assertTrue(fill.flags.owndata)

    def test_zero_radius_returns_owned_copy_and_empty_mask(self):
        atlas = np.full((3, 4, 4), [1, 2, 3, 255], dtype=np.uint8)
        coverage = np.zeros((3, 4), dtype=bool)

        result, fill = atlas_module.pad_texture_gutters(
            atlas, coverage, 0, return_fill_mask=True
        )

        np.testing.assert_array_equal(result, atlas)
        self.assertFalse(fill.any())
        self.assertTrue(result.flags.owndata)
        self.assertFalse(np.shares_memory(result, atlas))

    def test_tiled_result_matches_full_edt_at_tile_boundaries(self):
        random = np.random.default_rng(20260721)
        atlas = random.integers(0, 256, size=(19, 21, 4), dtype=np.uint8)
        coverage = np.zeros((19, 21), dtype=bool)
        coverage[1, 1] = True
        coverage[7:10, 7:10] = True
        coverage[17, 19] = True

        with mock.patch.object(atlas_module, "_PADDING_CORE_TILE", 8):
            for padding in (1, 2, 4):
                with self.subTest(padding=padding):
                    expected, expected_fill = self._reference(
                        atlas, coverage, padding
                    )
                    result, fill = atlas_module.pad_texture_gutters(
                        atlas, coverage, padding, return_fill_mask=True
                    )
                    np.testing.assert_array_equal(result, expected)
                    np.testing.assert_array_equal(fill, expected_fill)

    def test_rejects_invalid_inputs_and_positive_radius_without_coverage(self):
        atlas = np.zeros((3, 4, 4), dtype=np.uint8)
        coverage = np.ones((3, 4), dtype=bool)
        cases = (
            (atlas.astype(np.float32), coverage, 1),
            (atlas[..., :3], coverage, 1),
            (atlas, coverage.astype(np.uint8), 1),
            (atlas, coverage[:2], 1),
            (atlas, coverage, -1),
            (atlas, coverage, 1.0),
            (atlas, coverage, True),
            (atlas, np.zeros_like(coverage), 1),
        )
        for candidate_atlas, candidate_coverage, padding in cases:
            with self.subTest(
                atlas_shape=candidate_atlas.shape,
                coverage_shape=candidate_coverage.shape,
                padding=padding,
            ):
                with self.assertRaises(ValueError):
                    atlas_module.pad_texture_gutters(
                        candidate_atlas, candidate_coverage, padding
                    )


class SourceCameraDiagnosticTests(unittest.TestCase):
    def test_is_deterministic_colored_and_owned_without_mutating_inputs(self):
        source = np.array(
            [[-1, 0, 1, 2], [2, 1, 0, -1]], dtype=np.int32
        )
        coverage = np.array(
            [[False, True, True, False], [True, True, True, True]], dtype=bool
        )
        source_before = source.copy()
        coverage_before = coverage.copy()

        first = atlas_module.source_camera_diagnostic(source, coverage)
        second = atlas_module.source_camera_diagnostic(source, coverage)

        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[0, 0], [0, 0, 0, 0])
        np.testing.assert_array_equal(first[0, 3], [0, 0, 0, 0])
        np.testing.assert_array_equal(first[1, 3], [48, 48, 48, 255])
        np.testing.assert_array_equal(first[0, 1], first[1, 2])
        np.testing.assert_array_equal(first[0, 2], first[1, 1])
        self.assertFalse(np.array_equal(first[0, 1], first[0, 2]))
        self.assertFalse(np.array_equal(first[0, 2], first[1, 0]))
        self.assertEqual(first.dtype, np.uint8)
        self.assertEqual(first.shape, (2, 4, 4))
        self.assertTrue(first.flags.owndata)
        self.assertFalse(np.shares_memory(first, source))
        np.testing.assert_array_equal(source, source_before)
        np.testing.assert_array_equal(coverage, coverage_before)

    def test_rejects_invalid_ids_shapes_and_dtypes(self):
        source = np.array([[-1, 0], [1, 2]], dtype=np.int32)
        coverage = np.ones((2, 2), dtype=bool)
        cases = (
            (np.array([[-2, 0], [1, 2]], dtype=np.int32), coverage),
            (source.astype(np.int64), coverage),
            (source[..., None], coverage),
            (source, coverage.astype(np.uint8)),
            (source, coverage[:1]),
        )
        for invalid_source, invalid_coverage in cases:
            with self.subTest(
                source_shape=invalid_source.shape,
                source_dtype=invalid_source.dtype,
                coverage_shape=invalid_coverage.shape,
                coverage_dtype=invalid_coverage.dtype,
            ):
                with self.assertRaises(ValueError):
                    atlas_module.source_camera_diagnostic(
                        invalid_source, invalid_coverage
                    )

    def test_valid_color_generation_is_bounded_by_flat_chunk(self):
        chunk_size = 17
        source = (np.arange(103, dtype=np.int32) % 11).reshape(1, 103)
        coverage = np.ones(source.shape, dtype=bool)
        call_sizes = []
        original_colors = atlas_module._source_camera_colors

        def recording_colors(camera_ids):
            call_sizes.append(camera_ids.size)
            return original_colors(camera_ids)

        with mock.patch.object(
            atlas_module, "_DIAGNOSTIC_CHUNK", chunk_size
        ), mock.patch.object(
            atlas_module,
            "_source_camera_colors",
            side_effect=recording_colors,
        ):
            chunked = atlas_module.source_camera_diagnostic(source, coverage)

        expected = atlas_module.source_camera_diagnostic(source, coverage)
        np.testing.assert_array_equal(chunked, expected)
        self.assertGreater(len(call_sizes), 1)
        self.assertLessEqual(max(call_sizes), chunk_size)


class TexturedPartGlbExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.vertices = np.array(
            [[2.0, 3.0, 4.0], [5.0, 3.0, 4.0], [2.0, 7.0, 4.0]],
            dtype=np.float64,
        )
        self.faces = np.array([[0, 1, 2]], dtype=np.int64)
        self.normals = np.tile([[0.0, 0.0, 1.0]], (3, 1))
        self.uv = np.array(
            [[0.125, 0.25], [0.875, 0.25], [0.125, 0.75]],
            dtype=np.float64,
        )
        self.original_texture = Image.fromarray(
            np.arange(4 * 4 * 4, dtype=np.uint8).reshape(4, 4, 4),
            mode="RGBA",
        )
        self.emissive_texture = Image.new("RGBA", (2, 2), (9, 8, 7, 255))
        self.normal_texture = Image.new("RGBA", (2, 2), (127, 127, 255, 255))
        self.occlusion_texture = Image.new("RGBA", (2, 2), (63, 63, 63, 255))
        self.metallic_roughness_texture = Image.new(
            "RGBA", (2, 2), (1, 51, 179, 255)
        )
        self.material = PBRMaterial(
            name="source-material",
            emissiveFactor=[0.1, 0.2, 0.3],
            emissiveTexture=self.emissive_texture,
            baseColorFactor=[0.8, 0.7, 0.6, 0.5],
            metallicFactor=0.7,
            roughnessFactor=0.2,
            normalTexture=self.normal_texture,
            occlusionTexture=self.occlusion_texture,
            baseColorTexture=self.original_texture,
            metallicRoughnessTexture=self.metallic_roughness_texture,
            doubleSided=True,
            alphaMode="BLEND",
            alphaCutoff=0.42,
        )
        self.part = GeometryPart(
            name="chunk_007",
            vertices_world=self.vertices,
            faces=self.faces,
            normals_world=self.normals,
            uv=self.uv,
            material=self.material,
            base_color=self.original_texture.copy(),
            vertex_offset=0,
            face_offset=0,
        )
        self.atlas = np.arange(4 * 4 * 4, dtype=np.uint8).reshape(4, 4, 4)

    def tearDown(self):
        self.temporary.cleanup()

    def _temp_artifacts(self, path):
        return list(path.parent.glob(f".{path.name}.*"))

    def _material_with(self, atlas=None, **overrides):
        arguments = {
            "name": self.material.name,
            "emissiveFactor": self.material.emissiveFactor,
            "emissiveTexture": self.material.emissiveTexture,
            "baseColorFactor": self.material.baseColorFactor,
            "metallicFactor": self.material.metallicFactor,
            "roughnessFactor": self.material.roughnessFactor,
            "normalTexture": self.material.normalTexture,
            "occlusionTexture": self.material.occlusionTexture,
            "baseColorTexture": Image.fromarray(
                self.atlas if atlas is None else atlas, mode="RGBA"
            ),
            "metallicRoughnessTexture": self.material.metallicRoughnessTexture,
            "doubleSided": self.material.doubleSided,
            "alphaMode": self.material.alphaMode,
            "alphaCutoff": self.material.alphaCutoff,
        }
        arguments.update(overrides)
        return PBRMaterial(**arguments)

    def _write_validation_glb(
        self,
        path,
        *,
        vertices=None,
        faces=None,
        normals=None,
        uv=None,
        material=None,
        geometry_name=None,
        node_name=None,
        transform=None,
        extra_node=False,
    ):
        visual = TextureVisuals(
            uv=self.uv if uv is None else uv,
            material=self._material_with() if material is None else material,
        )
        mesh = trimesh.Trimesh(
            vertices=self.vertices if vertices is None else vertices,
            faces=self.faces if faces is None else faces,
            vertex_normals=self.normals if normals is None else normals,
            visual=visual,
            process=False,
            maintain_order=True,
        )
        scene = trimesh.Scene()
        scene.add_geometry(
            mesh,
            geom_name=self.part.name if geometry_name is None else geometry_name,
            node_name=self.part.name if node_name is None else node_name,
            transform=np.eye(4) if transform is None else transform,
        )
        if extra_node:
            scene.graph.update(
                frame_to="unexpected-node",
                frame_from=scene.graph.base_frame,
                matrix=np.eye(4),
            )
        path.write_bytes(
            trimesh.exchange.gltf.export_glb(
                scene,
                include_normals=True,
                unitize_normals=False,
            )
        )

    def _validate_written_glb(self, path):
        material = self._material_with()
        atlas_module._validate_exported_glb(
            path,
            self.part,
            atlas_module._snapshot_material_contract(material, self.atlas),
        )

    def test_roundtrip_preserves_geometry_uv_and_non_base_material_fields(self):
        path = self.root / "nested" / "textured.glb"
        replacement = self.atlas.copy()
        source_pixels = np.asarray(self.original_texture).copy()
        source_fields = {
            name: getattr(self.material, name)
            for name in (
                "name",
                "emissiveFactor",
                "emissiveTexture",
                "baseColorFactor",
                "metallicFactor",
                "roughnessFactor",
                "normalTexture",
                "occlusionTexture",
                "metallicRoughnessTexture",
                "doubleSided",
                "alphaMode",
                "alphaCutoff",
            )
        }
        source_snapshots = {
            name: value.copy() if isinstance(value, np.ndarray) else value
            for name, value in source_fields.items()
        }
        source_image_pixels = {
            name: np.asarray(value).copy()
            for name, value in source_fields.items()
            if isinstance(value, Image.Image)
        }
        original_export = trimesh.exchange.gltf.export_glb
        cloned = []

        def export_after_mutating_caller(scene, **kwargs):
            exported_material = next(iter(scene.geometry.values())).visual.material
            cloned.append(exported_material)
            self.atlas[:] = 0
            return original_export(scene, **kwargs)

        with mock.patch.object(
            atlas_module.trimesh.exchange.gltf,
            "export_glb",
            side_effect=export_after_mutating_caller,
        ):
            atlas_module.export_textured_part_glb(path, [self.part], self.atlas)

        reloaded = trimesh.load(path, force="scene", process=False)
        self.assertEqual(list(reloaded.geometry), [self.part.name])
        mesh = reloaded.geometry[self.part.name]
        node_name = next(iter(reloaded.graph.nodes_geometry))
        transform, geometry_name = reloaded.graph[node_name]
        self.assertEqual(geometry_name, self.part.name)
        np.testing.assert_allclose(transform, np.eye(4))
        np.testing.assert_allclose(mesh.vertices, self.vertices)
        np.testing.assert_array_equal(mesh.faces, self.faces)
        np.testing.assert_allclose(mesh.vertex_normals, self.normals)
        np.testing.assert_allclose(mesh.visual.uv, self.uv)
        np.testing.assert_array_equal(
            np.asarray(mesh.visual.material.baseColorTexture), replacement
        )
        self.assertAlmostEqual(mesh.visual.material.metallicFactor, 0.7)
        self.assertAlmostEqual(mesh.visual.material.roughnessFactor, 0.2)
        self.assertTrue(mesh.visual.material.doubleSided)
        self.assertEqual(mesh.visual.material.alphaMode, "BLEND")
        self.assertAlmostEqual(mesh.visual.material.alphaCutoff, 0.42)
        np.testing.assert_allclose(
            mesh.visual.material.emissiveFactor, [0.1, 0.2, 0.3]
        )

        self.assertEqual(len(cloned), 1)
        self.assertIsNot(cloned[0], self.material)
        for name, value in source_fields.items():
            cloned_value = getattr(cloned[0], name)
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(cloned_value, value)
            elif isinstance(value, Image.Image):
                self.assertIs(cloned_value, value)
            else:
                self.assertEqual(cloned_value, value)
        self.assertIsNot(cloned[0].baseColorTexture, self.original_texture)
        np.testing.assert_array_equal(
            np.asarray(cloned[0].baseColorTexture), replacement
        )
        self.assertIs(self.material.baseColorTexture, self.original_texture)
        np.testing.assert_array_equal(
            np.asarray(self.original_texture), source_pixels
        )
        for name, expected in source_snapshots.items():
            current = getattr(self.material, name)
            if isinstance(expected, np.ndarray):
                np.testing.assert_array_equal(current, expected)
            elif isinstance(expected, Image.Image):
                self.assertIs(current, expected)
                np.testing.assert_array_equal(
                    np.asarray(current), source_image_pixels[name]
                )
            else:
                self.assertEqual(current, expected)
        self.assertEqual(self._temp_artifacts(path), [])

    def test_rejects_invalid_path_atlas_and_part_cardinality(self):
        path = self.root / "output.glb"
        invalid_atlases = (
            self.atlas.astype(np.float32),
            self.atlas[..., :3],
            np.zeros((0, 4, 4), dtype=np.uint8),
            np.zeros((4, 0, 4), dtype=np.uint8),
        )
        for atlas in invalid_atlases:
            with self.subTest(shape=atlas.shape, dtype=atlas.dtype):
                with self.assertRaisesRegex(ValueError, "atlas_rgba"):
                    atlas_module.export_textured_part_glb(
                        path, [self.part], atlas
                    )

        for parts in ([], [self.part, self.part]):
            with self.subTest(part_count=len(parts)):
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    atlas_module.export_textured_part_glb(
                        path, parts, self.atlas
                    )

        with self.assertRaisesRegex(ValueError, "GeometryPart"):
            atlas_module.export_textured_part_glb(path, [object()], self.atlas)
        with self.assertRaisesRegex(ValueError, "target"):
            atlas_module.export_textured_part_glb(
                self.root, [self.part], self.atlas
            )

    def test_rejects_invalid_geometry_contract_before_creating_temp(self):
        path = self.root / "output.glb"
        invalid_values = (
            {"faces": np.array([[0, 1, 3]], dtype=np.int64)},
            {"faces": np.empty((0, 3), dtype=np.int64)},
            {"normals_world": np.zeros((3, 3))},
            {"normals_world": np.tile([[0.0, 0.0, 1.01]], (3, 1))},
        )
        for override in invalid_values:
            arguments = {
                "name": "chunk_007",
                "vertices_world": self.vertices,
                "faces": self.faces,
                "normals_world": self.normals,
                "uv": self.uv,
                "material": self.material,
                "base_color": self.original_texture.copy(),
                "vertex_offset": 0,
                "face_offset": 0,
            }
            arguments.update(override)
            part = GeometryPart(**arguments)
            with self.subTest(field=next(iter(override))):
                with self.assertRaisesRegex(ValueError, "GeometryPart"):
                    atlas_module.export_textured_part_glb(
                        path, [part], self.atlas
                    )
                self.assertFalse(path.exists())
                self.assertEqual(self._temp_artifacts(path), [])

    def test_validator_rejects_changed_or_invalid_geometry_values(self):
        cases = (
            (
                "invalid-face",
                {"faces": np.array([[0, 1, 3]], dtype=np.int64)},
            ),
            (
                "changed-face",
                {"faces": np.array([[0, 2, 1]], dtype=np.int64)},
            ),
            (
                "changed-vertex",
                {"vertices": self.vertices + [0.01, 0.0, 0.0]},
            ),
            (
                "nonfinite-vertex",
                {"vertices": self.vertices * np.nan},
            ),
            ("changed-uv", {"uv": self.uv + [0.01, 0.0]}),
            ("nonfinite-uv", {"uv": self.uv * np.nan}),
            (
                "changed-normal",
                {"normals": np.tile([[0.0, 1.0, 0.0]], (3, 1))},
            ),
            (
                "nonunit-normal",
                {"normals": np.tile([[0.0, 0.0, 2.0]], (3, 1))},
            ),
        )
        for name, overrides in cases:
            path = self.root / f"{name}.glb"
            self._write_validation_glb(path, **overrides)
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "face|vert|UV|normal"):
                    self._validate_written_glb(path)

    def test_validator_rejects_changed_atlas_pixels_and_dimensions(self):
        changed_pixel = self.atlas.copy()
        changed_pixel[2, 1, 3] ^= np.uint8(255)
        cases = (
            ("pixel", changed_pixel),
            ("dimensions", self.atlas[:3]),
            ("orientation", self.atlas[::-1].copy()),
        )
        for name, atlas in cases:
            path = self.root / f"atlas-{name}.glb"
            self._write_validation_glb(
                path, material=self._material_with(atlas=atlas)
            )
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "base texture|atlas"):
                    self._validate_written_glb(path)

    def test_validator_rejects_changed_pbr_factor_and_non_base_texture(self):
        changed_normal = self.normal_texture.copy()
        changed_normal.putpixel((1, 0), (1, 2, 3, 4))
        cases = (
            (
                "factor",
                self._material_with(roughnessFactor=0.25),
            ),
            (
                "texture",
                self._material_with(normalTexture=changed_normal),
            ),
            (
                "texture-presence",
                self._material_with(normalTexture=None),
            ),
            (
                "texture-size",
                self._material_with(
                    normalTexture=Image.new(
                        "RGBA", (3, 2), (127, 127, 255, 255)
                    )
                ),
            ),
            (
                "texture-mode",
                self._material_with(
                    normalTexture=Image.new("RGB", (2, 2), (127, 127, 255))
                ),
            ),
        )
        for name, material in cases:
            path = self.root / f"material-{name}.glb"
            self._write_validation_glb(path, material=material)
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "material|texture"):
                    self._validate_written_glb(path)

    def test_validator_rejects_wrong_name_node_and_transform(self):
        transform = trimesh.transformations.translation_matrix([1.0, 0.0, 0.0])
        cases = (
            ("geometry-name", {"geometry_name": "other"}),
            ("node-name", {"node_name": "other-node"}),
            ("transform", {"transform": transform}),
        )
        for name, overrides in cases:
            path = self.root / f"graph-{name}.glb"
            self._write_validation_glb(path, **overrides)
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "name|transform"):
                    self._validate_written_glb(path)

    def test_validator_rejects_extra_graph_only_node(self):
        path = self.root / "graph-extra-node.glb"
        self._write_validation_glb(path, extra_node=True)

        with self.assertRaisesRegex(ValueError, "graph|node"):
            self._validate_written_glb(path)

    def test_scene_material_mutation_cannot_change_expected_contract(self):
        path = self.root / "mutated-material.glb"
        path.write_bytes(b"old glb")
        original_export = trimesh.exchange.gltf.export_glb

        def mutate_material_then_export(scene, **kwargs):
            material = next(iter(scene.geometry.values())).visual.material
            material.name = "mutated-material"
            material.roughnessFactor = 0.91
            material.emissiveFactor = [0.9, 0.8, 0.7]
            material.normalTexture = Image.new(
                "RGBA", (2, 2), (1, 2, 3, 4)
            )
            return original_export(scene, **kwargs)

        with mock.patch.object(
            atlas_module.trimesh.exchange.gltf,
            "export_glb",
            side_effect=mutate_material_then_export,
        ):
            with self.assertRaises(atlas_module.AtomicWriteError) as context:
                atlas_module.export_textured_part_glb(
                    path, [self.part], self.atlas
                )

        self.assertFalse(context.exception.replaced)
        self.assertIn("material", str(context.exception))
        self.assertEqual(path.read_bytes(), b"old glb")
        self.assertEqual(self._temp_artifacts(path), [])

    def test_texture_hashing_chunks_are_bounded_by_scalar_count(self):
        path = self.root / "bounded-texture-hashing.glb"
        atlas = np.arange(9 * 11 * 4, dtype=np.uint8).reshape(9, 11, 4)
        update_sizes = []
        original_update = atlas_module._update_pixel_digest

        def recording_update(digest, scalar_chunk):
            update_sizes.append(scalar_chunk.size)
            original_update(digest, scalar_chunk)

        with mock.patch.object(
            atlas_module,
            "_update_pixel_digest",
            side_effect=recording_update,
        ), mock.patch.object(
            atlas_module,
            "_GLB_VALIDATION_CHUNK",
            7,
        ):
            atlas_module.export_textured_part_glb(path, [self.part], atlas)

        self.assertTrue(update_sizes)
        self.assertLessEqual(max(update_sizes), 7)

    def test_passes_source_arrays_without_eager_geometry_copies(self):
        path = self.root / "no-copies.glb"
        snapshots = {
            name: np.asarray(getattr(self.part, name)).copy()
            for name in ("vertices_world", "faces", "normals_world", "uv")
        }
        trimesh_arguments = []
        visual_arguments = []
        original_trimesh = atlas_module.trimesh.Trimesh
        original_visuals = atlas_module.TextureVisuals

        def record_trimesh(*args, **kwargs):
            trimesh_arguments.append(kwargs)
            return original_trimesh(*args, **kwargs)

        def record_visuals(*args, **kwargs):
            visual_arguments.append(kwargs)
            return original_visuals(*args, **kwargs)

        with mock.patch.object(
            atlas_module.trimesh,
            "Trimesh",
            side_effect=record_trimesh,
        ), mock.patch.object(
            atlas_module,
            "TextureVisuals",
            side_effect=record_visuals,
        ):
            atlas_module.export_textured_part_glb(path, [self.part], self.atlas)

        self.assertIs(trimesh_arguments[0]["vertices"], self.part.vertices_world)
        self.assertIs(trimesh_arguments[0]["faces"], self.part.faces)
        self.assertIs(
            trimesh_arguments[0]["vertex_normals"], self.part.normals_world
        )
        self.assertIs(visual_arguments[0]["uv"], self.part.uv)
        for array in (
            self.part.vertices_world,
            self.part.faces,
            self.part.normals_world,
            self.part.uv,
        ):
            self.assertFalse(array.flags.writeable)
        for name, expected in snapshots.items():
            np.testing.assert_array_equal(getattr(self.part, name), expected)

    def test_export_failure_cleans_temp_and_preserves_old_final(self):
        path = self.root / "output.glb"
        path.write_bytes(b"old glb")

        with mock.patch.object(
            atlas_module.trimesh.exchange.gltf,
            "export_glb",
            side_effect=KeyboardInterrupt("export interrupted"),
        ):
            with self.assertRaises(KeyboardInterrupt) as context:
                atlas_module.export_textured_part_glb(
                    path, [self.part], self.atlas
                )

        self.assertEqual(str(context.exception), "export interrupted")
        self.assertFalse(context.exception.replaced)
        self.assertEqual(path.read_bytes(), b"old glb")
        self.assertEqual(self._temp_artifacts(path), [])

    def test_reload_validation_failure_cleans_temp_and_preserves_old_final(self):
        path = self.root / "output.glb"
        path.write_bytes(b"old glb")

        with mock.patch.object(
            atlas_module.trimesh,
            "load",
            side_effect=ValueError("temporary GLB is invalid"),
        ):
            with self.assertRaises(atlas_module.AtomicWriteError) as context:
                atlas_module.export_textured_part_glb(
                    path, [self.part], self.atlas
                )

        self.assertFalse(context.exception.replaced)
        self.assertIn("temporary GLB is invalid", str(context.exception))
        self.assertEqual(path.read_bytes(), b"old glb")
        self.assertEqual(self._temp_artifacts(path), [])

    def test_directory_fsync_failure_marks_replaced_and_cleans_temp(self):
        path = self.root / "output.glb"
        path.write_bytes(b"old glb")

        with mock.patch.object(
            atlas_module,
            "_fsync_directory",
            side_effect=OSError("directory fsync failed"),
        ):
            with self.assertRaises(atlas_module.AtomicWriteError) as context:
                atlas_module.export_textured_part_glb(
                    path, [self.part], self.atlas
                )

        self.assertTrue(context.exception.replaced)
        self.assertTrue(context.exception.committed)
        self.assertNotEqual(path.read_bytes(), b"old glb")
        reloaded = trimesh.load(path, force="scene", process=False)
        self.assertEqual(len(reloaded.geometry), 1)
        self.assertEqual(self._temp_artifacts(path), [])


class AtomicImageAndJsonWriterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.rgba = np.arange(3 * 4 * 4, dtype=np.uint8).reshape(3, 4, 4)

    def tearDown(self):
        self.temporary.cleanup()

    def _temp_artifacts(self):
        return [path for path in self.root.rglob(".*.tmp")]

    def test_png_and_json_roundtrip_use_unique_cleaned_temps(self):
        png_path = self.root / "nested" / "diagnostic.data"
        json_path = self.root / "nested" / "report.data"
        real_mkstemp = atlas_module.tempfile.mkstemp
        temp_names = []

        def recording_mkstemp(*args, **kwargs):
            fd, name = real_mkstemp(*args, **kwargs)
            temp_names.append(name)
            return fd, name

        with mock.patch.object(
            atlas_module.tempfile, "mkstemp", side_effect=recording_mkstemp
        ):
            atlas_module.write_png_atomic(png_path, self.rgba)
            atlas_module.write_json_atomic(
                json_path, {"z": [2, 1], "a": {"value": "ok"}}
            )

        with Image.open(png_path) as image:
            self.assertEqual(image.format, "PNG")
            np.testing.assert_array_equal(np.asarray(image), self.rgba)
        self.assertEqual(
            json_path.read_text(encoding="utf-8"),
            '{\n  "a": {\n    "value": "ok"\n  },\n  "z": [\n    2,\n    1\n  ]\n}\n',
        )
        self.assertEqual(
            json.loads(json_path.read_text()),
            {"a": {"value": "ok"}, "z": [2, 1]},
        )
        self.assertEqual(len(temp_names), 2)
        self.assertEqual(len(set(temp_names)), 2)
        self.assertEqual(self._temp_artifacts(), [])

    def test_png_accepts_grayscale_and_rgb_and_rejects_invalid_arrays(self):
        for channels in (None, 3):
            array = np.arange(12, dtype=np.uint8).reshape(3, 4)
            if channels is not None:
                array = np.repeat(array[..., None], channels, axis=2)
            path = self.root / f"image-{channels}.png"
            atlas_module.write_png_atomic(path, array)
            with Image.open(path) as image:
                np.testing.assert_array_equal(np.asarray(image), array)

        invalid = (
            self.rgba.astype(np.float32),
            self.rgba[..., :2],
            self.rgba[..., :1],
            np.zeros((2, 3, 4, 1), dtype=np.uint8),
        )
        for index, array in enumerate(invalid):
            with self.subTest(index=index, shape=array.shape, dtype=array.dtype):
                with self.assertRaises(ValueError):
                    atlas_module.write_png_atomic(
                        self.root / f"invalid-{index}.png", array
                    )

    def test_image_save_base_exception_cleans_temp_and_preserves_old_final(self):
        path = self.root / "diagnostic.png"
        path.write_bytes(b"old png")

        with mock.patch.object(Image.Image, "save", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                atlas_module.write_png_atomic(path, self.rgba)

        self.assertEqual(path.read_bytes(), b"old png")
        self.assertEqual(self._temp_artifacts(), [])

    def test_fdopen_failure_cleans_temp_and_preserves_old_final(self):
        path = self.root / "report.json"
        path.write_text("old json", encoding="utf-8")

        with mock.patch.object(
            atlas_module.os, "fdopen", side_effect=OSError("fdopen failed")
        ):
            with self.assertRaisesRegex(OSError, "fdopen failed"):
                atlas_module.write_json_atomic(path, {"new": True})

        self.assertEqual(path.read_text(encoding="utf-8"), "old json")
        self.assertEqual(self._temp_artifacts(), [])

    def test_replace_failure_cleans_temp_and_preserves_old_final(self):
        path = self.root / "diagnostic.png"
        path.write_bytes(b"old png")

        with mock.patch.object(
            atlas_module.os, "replace", side_effect=OSError("replace failed")
        ):
            with self.assertRaisesRegex(OSError, "replace failed"):
                atlas_module.write_png_atomic(path, self.rgba)

        self.assertEqual(path.read_bytes(), b"old png")
        self.assertEqual(self._temp_artifacts(), [])

    def test_success_fsyncs_parent_directory_after_replace(self):
        path = self.root / "nested" / "report.json"
        original_fsync_directory = atlas_module._fsync_directory

        with mock.patch.object(
            atlas_module,
            "_fsync_directory",
            wraps=original_fsync_directory,
        ) as fsync_directory:
            atlas_module.write_json_atomic(path, {"committed": True})

        fsync_directory.assert_called_once_with(path.parent)
        self.assertEqual(json.loads(path.read_text()), {"committed": True})

    def test_file_fsync_failure_is_pre_replace_and_preserves_old_final(self):
        path = self.root / "report.json"
        path.write_text("old json", encoding="utf-8")

        with mock.patch.object(
            atlas_module.os, "fsync", side_effect=OSError("file fsync failed")
        ):
            with self.assertRaises(atlas_module.AtomicWriteError) as context:
                atlas_module.write_json_atomic(path, {"new": True})

        self.assertFalse(context.exception.replaced)
        self.assertFalse(context.exception.committed)
        self.assertIn("file fsync failed", str(context.exception))
        self.assertEqual(path.read_text(encoding="utf-8"), "old json")
        self.assertEqual(self._temp_artifacts(), [])

    def test_directory_fsync_failure_reports_committed_new_final(self):
        path = self.root / "report.json"
        path.write_text("old json", encoding="utf-8")

        with mock.patch.object(
            atlas_module,
            "_fsync_directory",
            side_effect=OSError("directory fsync failed"),
        ):
            with self.assertRaises(atlas_module.AtomicWriteError) as context:
                atlas_module.write_json_atomic(path, {"new": True})

        self.assertTrue(context.exception.replaced)
        self.assertTrue(context.exception.committed)
        self.assertIn("committed", str(context.exception))
        self.assertEqual(json.loads(path.read_text()), {"new": True})
        self.assertEqual(self._temp_artifacts(), [])

    def test_replace_then_interrupt_reports_committed_and_keeps_new_final(self):
        path = self.root / "report.json"
        path.write_text("old json", encoding="utf-8")
        original_replace = os.replace

        def replace_then_interrupt(source, destination):
            original_replace(source, destination)
            raise KeyboardInterrupt("interrupt after replace")

        with mock.patch.object(
            atlas_module.os,
            "replace",
            side_effect=replace_then_interrupt,
        ):
            with self.assertRaises(KeyboardInterrupt) as context:
                atlas_module.write_json_atomic(path, {"new": True})

        self.assertTrue(context.exception.replaced)
        self.assertTrue(context.exception.committed)
        self.assertEqual(json.loads(path.read_text()), {"new": True})
        self.assertEqual(self._temp_artifacts(), [])

    def test_cleanup_failure_does_not_mask_primary_base_exception(self):
        path = self.root / "diagnostic.png"
        path.write_bytes(b"old png")

        with mock.patch.object(
            Image.Image,
            "save",
            side_effect=KeyboardInterrupt("primary interrupt"),
        ), mock.patch.object(
            Path,
            "unlink",
            side_effect=OSError("cleanup failed"),
        ):
            with self.assertRaises(KeyboardInterrupt) as context:
                atlas_module.write_png_atomic(path, self.rgba)

        self.assertEqual(str(context.exception), "primary interrupt")
        self.assertFalse(context.exception.replaced)
        self.assertEqual(path.read_bytes(), b"old png")

    def test_repeated_fdopen_failures_do_not_leak_descriptors(self):
        descriptor_dir = Path("/proc/self/fd")
        if not descriptor_dir.is_dir():
            self.skipTest("descriptor accounting requires /proc/self/fd")
        before = len(list(descriptor_dir.iterdir()))

        with mock.patch.object(
            atlas_module.os,
            "fdopen",
            side_effect=OSError("fdopen failed"),
        ):
            for index in range(20):
                with self.assertRaises(atlas_module.AtomicWriteError):
                    atlas_module.write_json_atomic(
                        self.root / f"failure-{index}.json", {"x": index}
                    )

        after = len(list(descriptor_dir.iterdir()))
        self.assertEqual(after, before)
        self.assertEqual(self._temp_artifacts(), [])

    def test_directory_fsync_closes_owned_descriptor_on_failure(self):
        with mock.patch.object(
            atlas_module.os, "open", return_value=123
        ) as open_directory, mock.patch.object(
            atlas_module.os,
            "fsync",
            side_effect=OSError("directory sync failed"),
        ), mock.patch.object(atlas_module.os, "close") as close_directory:
            with self.assertRaisesRegex(OSError, "directory sync failed"):
                atlas_module._fsync_directory(self.root)

        open_directory.assert_called_once()
        close_directory.assert_called_once_with(123)

    def test_json_rejects_non_strict_values_without_replacing_final(self):
        cyclic = []
        cyclic.append(cyclic)
        reports = (
            {"value": float("nan")},
            {"value": float("inf")},
            {"value": float("-inf")},
            {"value": np.float32(1.0)},
            {"value": cyclic},
        )
        path = self.root / "report.json"

        for report in reports:
            path.write_text("old json", encoding="utf-8")
            with self.subTest(value_type=type(report["value"]).__name__):
                with self.assertRaises(atlas_module.AtomicWriteError) as context:
                    atlas_module.write_json_atomic(path, report)
                self.assertFalse(context.exception.replaced)
                self.assertLess(len(str(context.exception)), 300)
                self.assertEqual(path.read_text(encoding="utf-8"), "old json")
                self.assertEqual(self._temp_artifacts(), [])


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class UvRasterizationCudaTests(unittest.TestCase):
    def test_rasterization_ignores_global_default_float_dtype(self):
        uv = np.array([[0, 1], [1, 1], [0, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        vertices = np.array(
            [[10, 0, 0], [20, 0, 0], [10, 10, 0]], dtype=np.float32
        )
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            raster = rasterize_uv_atlas(
                uv, faces, vertices, (8, 8), device="cuda"
            )
        finally:
            torch.set_default_dtype(previous_dtype)

        self.assertEqual(raster.face_ids.dtype, np.int32)
        self.assertEqual(raster.positions_world.dtype, np.float32)

    def test_rasterizes_top_left_uv_triangle_and_reconstructs_positions(self):
        uv = np.array([[0, 1], [1, 1], [0, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        vertices = np.array(
            [[10, 0, 0], [20, 0, 0], [10, 10, 0]], dtype=np.float32
        )

        raster = rasterize_uv_atlas(uv, faces, vertices, (8, 8), device="cuda")

        self.assertEqual(raster.face_ids.shape, (8, 8))
        self.assertEqual(raster.face_ids.dtype, np.int32)
        self.assertEqual(raster.positions_world.shape, (8, 8, 3))
        self.assertEqual(raster.positions_world.dtype, np.float32)
        self.assertTrue(raster.face_ids.flags.owndata)
        self.assertTrue(raster.positions_world.flags.owndata)
        self.assertFalse(raster.face_ids.flags.writeable)
        self.assertFalse(raster.positions_world.flags.writeable)
        self.assertFalse(np.shares_memory(raster.face_ids, faces))
        self.assertFalse(np.shares_memory(raster.positions_world, vertices))
        self.assertEqual(int(raster.face_ids[1, 1]), 0)
        self.assertEqual(int(raster.face_ids[6, 0]), 0)
        self.assertEqual(int(raster.face_ids[6, 6]), -1)

        valid = raster.face_ids >= 0
        self.assertTrue(np.isfinite(raster.positions_world[valid]).all())
        self.assertTrue(np.isnan(raster.positions_world[~valid]).all())
        np.testing.assert_allclose(
            raster.positions_world[1, 1], [11.875, 1.875, 0], atol=1e-5
        )
        np.testing.assert_allclose(
            raster.positions_world[6, 0], [10.625, 8.125, 0], atol=1e-5
        )

    def test_degenerate_uv_face_remains_background(self):
        uv = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        vertices = np.eye(3, dtype=np.float32)

        raster = rasterize_uv_atlas(uv, faces, vertices, (8, 8), device="cuda")

        self.assertTrue(np.all(raster.face_ids == -1))
        self.assertTrue(np.isnan(raster.positions_world).all())


if __name__ == "__main__":
    unittest.main()
