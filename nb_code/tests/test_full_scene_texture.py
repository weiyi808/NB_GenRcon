import io
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals


class ChunkDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.path = self.root / "chunk_transforms.json"

    def tearDown(self):
        self.temporary.cleanup()

    def _write(self, payload):
        self.path.write_text(json.dumps(payload), encoding="utf-8")

    def test_discovers_sorted_zero_padded_names(self):
        from nb_code.full_scene_texture import discover_chunk_names

        self._write(
            {"chunks": [{"index": 7}, {"index": 0}, {"index": 12}]}
        )

        self.assertEqual(
            discover_chunk_names(self.path),
            ("chunk_000", "chunk_007", "chunk_012"),
        )

    def test_rejects_invalid_chunk_metadata(self):
        from nb_code.full_scene_texture import discover_chunk_names

        cases = (
            ({}, "nonempty"),
            ({"chunks": []}, "nonempty"),
            ({"chunks": [1]}, "object"),
            ({"chunks": [{}]}, "integer"),
            ({"chunks": [{"index": True}]}, "integer"),
            ({"chunks": [{"index": -1}]}, "nonnegative"),
            (
                {"chunks": [{"index": 1}, {"index": 1}]},
                "duplicate",
            ),
        )
        for payload, message in cases:
            with self.subTest(message=message):
                self._write(payload)
                with self.assertRaisesRegex(ValueError, message):
                    discover_chunk_names(self.path)


class FullSceneParserTests(unittest.TestCase):
    def test_new_visibility_controls_reach_chunk_process(self):
        from nb_code.full_scene_texture import build_parser, config_from_arguments, build_bake_command
        config = config_from_arguments(build_parser().parse_args([
            "--connect-uv-seams", "--recover-subpixel-faces",
        ]))
        command = build_bake_command(config, "chunk_007")
        self.assertIn("--connect-uv-seams", command)
        self.assertIn("--recover-subpixel-faces", command)

    def test_parser_uses_exact_defaults(self):
        from nb_code.full_scene_texture import (
            DEFAULT_PYTHON,
            DEFAULT_SCENE_DIR,
            build_parser,
            config_from_arguments,
        )

        arguments = build_parser().parse_args([])
        config = config_from_arguments(arguments)

        self.assertEqual(config.scene_dir, DEFAULT_SCENE_DIR)
        self.assertEqual(
            config.output_dir,
            DEFAULT_SCENE_DIR / "texture_projection_uv_regions_all",
        )
        self.assertEqual(config.python, DEFAULT_PYTHON)
        self.assertEqual(config.mode, "resume")
        self.assertFalse(config.dry_run)
        self.assertEqual(config.visibility_size, 1024)
        self.assertEqual(config.atlas_size, 4096)
        self.assertEqual(config.padding_pixels, 4)
        self.assertEqual(config.gutter_padding_pixels, 16)
        self.assertEqual(config.sample_chunk, 1_000_000)
        self.assertEqual(config.region_max_normal_angle, 20.0)
        self.assertEqual(config.region_min_camera_coverage, 0.60)
        self.assertEqual(config.near, 0.01)
        self.assertEqual(config.far, 1000.0)
        self.assertEqual(config.device, "cuda")

    def test_resume_and_force_are_mutually_exclusive(self):
        from nb_code.full_scene_texture import build_parser

        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--resume", "--force"])

    def test_rejects_invalid_numeric_controls(self):
        from nb_code.full_scene_texture import (
            build_parser,
            config_from_arguments,
        )

        cases = (
            ("--visibility-size", "0", "visibility_size"),
            ("--atlas-size", "0", "atlas_size"),
            ("--padding-pixels", "-1", "padding_pixels"),
            ("--gutter-padding-pixels", "-1", "gutter_padding_pixels"),
            ("--sample-chunk", "0", "sample_chunk"),
            ("--region-max-normal-angle", "181", "normal angle"),
            ("--region-min-camera-coverage", "1.1", "coverage"),
            ("--near", "0", "near"),
            ("--far", "0.001", "near"),
        )
        for flag, value, message in cases:
            with self.subTest(flag=flag):
                arguments = build_parser().parse_args([flag, value])
                with self.assertRaisesRegex(ValueError, message):
                    config_from_arguments(arguments)


class DryRunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.scene_dir = self.root / "scene"
        self.scene_dir.mkdir()
        for name in ("scene.glb", "cameras.json"):
            (self.scene_dir / name).write_bytes(b"fixture")
        (self.scene_dir / "chunk_transforms.json").write_text(
            json.dumps({"chunks": [{"index": 2}, {"index": 0}]}),
            encoding="utf-8",
        )
        self.output_dir = self.root / "not-created"

    def tearDown(self):
        self.temporary.cleanup()

    def test_builds_exact_region_bake_command(self):
        from nb_code.full_scene_texture import (
            FullSceneConfig,
            build_bake_command,
        )

        config = FullSceneConfig(
            scene_dir=self.scene_dir,
            output_dir=self.output_dir,
            python=Path("/env/bin/python"),
        )

        command = build_bake_command(config, "chunk_002")

        self.assertEqual(command[0], "/env/bin/python")
        self.assertEqual(command[1:3], (
            str(Path(__file__).parents[1] / "project_texture.py"),
            "bake-region-view",
        ))
        self.assertEqual(
            command[command.index("--output-dir") + 1],
            str(self.output_dir / "chunks" / "chunk_002"),
        )
        self.assertEqual(
            command[command.index("--part-name") + 1], "chunk_002"
        )
        self.assertEqual(
            command[command.index("--region-min-camera-coverage") + 1],
            "0.6",
        )
        self.assertEqual(
            command[command.index("--gutter-padding-pixels") + 1], "16"
        )

    def test_dry_run_prints_sorted_commands_without_writes(self):
        from nb_code.full_scene_texture import FullSceneConfig, run_full_scene

        stream = io.StringIO()
        config = FullSceneConfig(
            scene_dir=self.scene_dir,
            output_dir=self.output_dir,
            python=Path("/env/bin/python"),
            dry_run=True,
        )

        with mock.patch(
            "nb_code.full_scene_texture.validate_scene_chunk_names"
        ):
            result = run_full_scene(config, stream=stream)

        self.assertEqual(result, 0)
        output = stream.getvalue()
        self.assertLess(output.index("chunk_000"), output.index("chunk_002"))
        self.assertEqual(output.count("bake-region-view"), 2)
        self.assertIn("scene_region_textured.glb", output)
        self.assertFalse(self.output_dir.exists())

    def test_dry_run_rejects_missing_core_input(self):
        from nb_code.full_scene_texture import FullSceneConfig, run_full_scene

        (self.scene_dir / "cameras.json").unlink()
        config = FullSceneConfig(
            scene_dir=self.scene_dir,
            output_dir=self.output_dir,
            python=Path("/env/bin/python"),
            dry_run=True,
        )

        with mock.patch(
            "nb_code.full_scene_texture.validate_scene_chunk_names"
        ):
            with self.assertRaisesRegex(FileNotFoundError, "cameras.json"):
                run_full_scene(config, stream=io.StringIO())


class SceneChunkPreflightTests(unittest.TestCase):
    def test_requires_each_discovered_chunk_exactly_once(self):
        from nb_code import full_scene_texture

        config = full_scene_texture.FullSceneConfig(
            scene_dir=Path("/scene"),
            output_dir=Path("/output"),
            python=Path("/python"),
        )
        loaded = SimpleNamespace(
            parts=(
                SimpleNamespace(name="chunk_000"),
                SimpleNamespace(name="chunk_001"),
                SimpleNamespace(name="chunk_001"),
            )
        )
        with mock.patch.object(
            full_scene_texture, "load_glb_scene", return_value=loaded
        ):
            with self.assertRaisesRegex(ValueError, "chunk_001.*2"):
                full_scene_texture.validate_scene_chunk_names(
                    config, ("chunk_000", "chunk_001")
                )
            with self.assertRaisesRegex(ValueError, "chunk_002.*0"):
                full_scene_texture.validate_scene_chunk_names(
                    config, ("chunk_000", "chunk_002")
                )


class ResumeValidationTests(unittest.TestCase):
    def setUp(self):
        from nb_code.full_scene_texture import (
            FullSceneConfig,
            expected_chunk_artifacts,
        )

        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.scene_dir = self.root / "scene"
        self.output_dir = self.root / "output"
        self.chunk_name = "chunk_003"
        self.chunk_dir = self.output_dir / "chunks" / self.chunk_name
        self.scene_dir.mkdir()
        self.chunk_dir.mkdir(parents=True)
        self.config = FullSceneConfig(
            scene_dir=self.scene_dir,
            output_dir=self.output_dir,
            python=Path("/env/bin/python"),
            atlas_size=4,
        )
        self.artifacts = expected_chunk_artifacts(self.chunk_name)
        rgba = np.zeros((4, 4, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        for key in ("atlas", "source_camera", "region_ids", "region_camera"):
            Image.fromarray(rgba, mode="RGBA").save(
                self.chunk_dir / self.artifacts[key]
            )
        gutter = np.zeros((4, 4, 4), dtype=np.uint8)
        gutter.reshape(-1, 4)[:8] = [255, 255, 255, 255]
        Image.fromarray(gutter, mode="RGBA").save(
            self.chunk_dir / self.artifacts["gutter_fill"]
        )
        (self.chunk_dir / self.artifacts["textured_glb"]).write_bytes(
            b"glb fixture"
        )
        self.input_summary = {
            "scene_glb": {"sha256": "1" * 64, "size_bytes": 10},
            "cameras_json": {"sha256": "2" * 64, "size_bytes": 11},
            "chunk_transforms_json": {
                "sha256": "3" * 64,
                "size_bytes": 12,
            },
            "camera_images": {
                "manifest_sha256": "4" * 64,
                "reference_count": 2,
                "file_count": 2,
                "files": [],
            },
        }
        self.report = {
            "assignment_mode": "region",
            "requested_part_name": self.chunk_name,
            "scene_frame": "glb-zup",
            "selected": {
                "part_count": 1,
                "vertex_count": 3,
                "face_count": 1,
            },
            "observed_faces": {"count": 1, "ratio": 1.0},
            "atlas_covered_texels": {"count": 16, "ratio": 1.0},
            "covered_texel_provenance": {
                "direct_projected": {"count": 8, "ratio_of_covered": 0.5},
                "padding_filled": {"count": 2, "ratio_of_covered": 0.125},
                "unchanged_original_fallback": {
                    "count": 6,
                    "ratio_of_covered": 0.375,
                },
            },
            "visibility_size": 1024,
            "atlas_size": 4,
            "padding_pixels": 4,
            "gutter_padding_pixels": 16,
            "gutter_filled": {"count": 8, "ratio_of_atlas": 0.5},
            "sample_chunk": 1_000_000,
            "near": 0.01,
            "far": 1000.0,
            "device": "cuda",
            "region_selection": {
                "max_normal_angle_degrees": 20.0,
                "min_camera_coverage": 0.60,
                "region_count": 1,
                "selected_region_count": 1,
                "rejected_region_count": 0,
            },
            "projected_camera_switches": {
                "horizontal": {
                    "valid_pairs": 4,
                    "switches": 0,
                    "rate": 0.0,
                },
                "vertical": {
                    "valid_pairs": 4,
                    "switches": 0,
                    "rate": 0.0,
                },
            },
            "prepublication_seconds": 1.0,
            "outputs": {
                key: self.artifacts[key]
                for key in (
                    "atlas",
                    "source_camera",
                    "gutter_fill",
                    "textured_glb",
                    "report",
                )
            },
            "standalone_diagnostics": {
                key: self.artifacts[key]
                for key in ("region_ids", "region_camera")
            },
            "inputs": self.input_summary,
        }
        self._write_report()
        self._write_marker()
        self.loaded = SimpleNamespace(
            parts=(
                SimpleNamespace(
                    name=self.chunk_name,
                    vertices_world=np.zeros((3, 3), dtype=np.float64),
                    faces=np.array([[0, 1, 2]], dtype=np.int64),
                    base_color=Image.new("RGBA", (4, 4), (0, 0, 0, 255)),
                ),
            )
        )

    def tearDown(self):
        self.temporary.cleanup()

    def _write_report(self, *, update_marker=True):
        (self.chunk_dir / self.artifacts["report"]).write_text(
            json.dumps(self.report), encoding="utf-8"
        )
        if update_marker and (
            self.chunk_dir / ".full_scene_complete.json"
        ).exists():
            self._write_marker()

    def _write_marker(self):
        records = {}
        for key, filename in self.artifacts.items():
            path = self.chunk_dir / filename
            records[key] = {
                "filename": filename,
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        marker = {
            "version": 1,
            "chunk_name": self.chunk_name,
            "parameters": {
                "visibility_size": 1024,
                "atlas_size": 4,
                "padding_pixels": 4,
                "gutter_padding_pixels": 16,
                "sample_chunk": 1_000_000,
                "region_max_normal_angle": 20.0,
                "region_min_camera_coverage": 0.60,
                "near": 0.01,
                "far": 1000.0,
                "device": "cuda",
                "scene_frame": "glb-zup",
            },
            "inputs": self.input_summary,
            "artifacts": records,
        }
        (self.chunk_dir / ".full_scene_complete.json").write_text(
            json.dumps(marker), encoding="utf-8"
        )

    def _validate(self):
        from nb_code import full_scene_texture

        with mock.patch.object(
            full_scene_texture,
            "build_current_input_summary",
            return_value=self.input_summary,
        ), mock.patch.object(
            full_scene_texture, "load_glb_scene", return_value=self.loaded
        ):
            return full_scene_texture.validate_resumable_chunk(
                self.config, self.chunk_name
            )

    def test_accepts_matching_complete_chunk(self):
        result = self._validate()

        self.assertTrue(result.valid, result.reason)
        self.assertEqual(result.reason, "validated")
        self.assertEqual(result.report, self.report)

    def test_old_completion_is_not_reused_for_new_surface_modes(self):
        from dataclasses import replace
        original = self.config
        for mode in ("connect_uv_seams", "recover_subpixel_faces"):
            with self.subTest(mode=mode):
                self.config = replace(original, **{mode: True})
                self.assertFalse(self._validate().valid)
        self.config = original

    def test_accepts_resolved_cuda_zero_for_requested_cuda_alias(self):
        self.report["device"] = "cuda:0"
        self._write_report()

        result = self._validate()

        self.assertTrue(result.valid, result.reason)

    def test_rejects_changed_parameter_and_input_manifest(self):
        self.report["atlas_size"] = 8
        self._write_report()
        self.assertIn("atlas_size", self._validate().reason)

        self.report["atlas_size"] = 4
        self.report["inputs"] = dict(self.input_summary)
        self.report["inputs"]["scene_glb"] = {
            "sha256": "0" * 64,
            "size_bytes": 10,
        }
        self._write_report()
        self.assertIn("input", self._validate().reason)

    def test_rejects_missing_or_invalid_artifact(self):
        atlas = self.chunk_dir / self.artifacts["atlas"]
        atlas.unlink()
        self.assertIn("missing", self._validate().reason)

        atlas.write_bytes(b"not a png")
        self._write_marker()
        self.assertIn("PNG", self._validate().reason)

    def test_rejects_nonbinary_gutter_diagnostic(self):
        invalid = np.zeros((4, 4, 4), dtype=np.uint8)
        invalid[0, 0] = [10, 20, 30, 255]
        Image.fromarray(invalid, mode="RGBA").save(
            self.chunk_dir / self.artifacts["gutter_fill"]
        )
        self._write_marker()

        self.assertIn("binary", self._validate().reason)

    def test_rejects_gutter_count_mismatch(self):
        self.report["gutter_filled"]["count"] = 7
        self._write_report()

        self.assertIn("gutter", self._validate().reason)
        self.assertIn("count", self._validate().reason)

    def test_rejects_nonfinite_report_and_wrong_output_contract(self):
        self.report["bad"] = float("nan")
        self._write_report()
        self.assertIn("finite", self._validate().reason)

        self.report.pop("bad")
        self.report["outputs"]["atlas"] = "wrong.png"
        self._write_report()
        self.assertIn("outputs", self._validate().reason)

    def test_rejects_report_missing_fields_required_after_merge(self):
        self.report.pop("projected_camera_switches")
        self._write_report()

        result = self._validate()

        self.assertIn("projected_camera_switches", result.reason)

    def test_rejects_glb_name_and_count_mismatch(self):
        self.loaded.parts[0].name = "chunk_999"
        self.assertIn("name", self._validate().reason)

        self.loaded.parts[0].name = self.chunk_name
        self.loaded.parts[0].faces = np.array(
            [[0, 1, 2], [0, 2, 1]], dtype=np.int64
        )
        self.assertIn("count", self._validate().reason)

    def test_rejects_glb_with_stale_embedded_base_color_texture(self):
        self.loaded.parts[0].base_color = Image.new(
            "RGBA", (2, 2), (255, 0, 0, 255)
        )

        result = self._validate()

        self.assertIn("base-color", result.reason)

    def test_rejects_missing_marker_and_changed_region_diagnostic(self):
        marker = self.chunk_dir / ".full_scene_complete.json"
        marker.unlink()
        self.assertIn("completion marker", self._validate().reason)

        self._write_marker()
        changed = np.zeros((4, 4, 4), dtype=np.uint8)
        changed[..., 0] = 255
        changed[..., 3] = 255
        Image.fromarray(changed, mode="RGBA").save(
            self.chunk_dir / self.artifacts["region_ids"]
        )
        self.assertIn("completion marker", self._validate().reason)


class FullSceneMergeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.chunk_paths = {}
        self.expected_colors = {}
        for index, color in ((0, (220, 20, 30, 255)), (2, (10, 180, 40, 255))):
            name = f"chunk_{index:03d}"
            path = self.root / f"{name}.glb"
            self._write_textured_chunk(path, name, index * 2.0, color)
            self.chunk_paths[name] = path
            self.expected_colors[name] = color
        self.destination = self.root / "scene_region_textured.glb"

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def _write_textured_chunk(path, name, x_offset, color):
        vertices = np.array(
            [
                [x_offset, 0.0, 0.0],
                [x_offset + 1.0, 0.0, 0.0],
                [x_offset, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        uv = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)
        texture = Image.new("RGBA", (2, 2), color)
        material = PBRMaterial(
            name=f"{name}_material",
            baseColorTexture=texture,
            metallicFactor=0.2 + x_offset * 0.01,
            roughnessFactor=0.7,
        )
        visual = TextureVisuals(uv=uv, material=material)
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            vertex_normals=np.tile([[0.0, 0.0, 1.0]], (3, 1)),
            visual=visual,
            process=False,
            maintain_order=True,
        )
        scene = trimesh.Scene()
        scene.add_geometry(
            mesh, node_name=name, geom_name=name, transform=np.eye(4)
        )
        path.write_bytes(
            trimesh.exchange.gltf.export_glb(
                scene, include_normals=True, unitize_normals=False
            )
        )

    def test_merges_distinct_textured_chunks_and_preserves_contracts(self):
        from nb_code.full_scene_texture import merge_textured_chunks
        from nb_code.texture_projection.glb_io import load_glb_scene

        result = merge_textured_chunks(
            ("chunk_002", "chunk_000"),
            self.chunk_paths,
            self.destination,
        )

        self.assertEqual(result.chunk_names, ("chunk_000", "chunk_002"))
        self.assertEqual(result.geometry_count, 2)
        self.assertEqual(result.vertex_count, 6)
        self.assertEqual(result.face_count, 2)
        self.assertEqual(result.path, self.destination)
        self.assertEqual(result.size_bytes, self.destination.stat().st_size)
        self.assertEqual(len(result.sha256), 64)

        loaded = load_glb_scene(self.destination)
        self.assertEqual(
            {part.name for part in loaded.parts},
            {"chunk_000", "chunk_002"},
        )
        for part in loaded.parts:
            source = load_glb_scene(self.chunk_paths[part.name]).parts[0]
            np.testing.assert_array_equal(part.faces, source.faces)
            np.testing.assert_allclose(
                part.vertices_world,
                source.vertices_world,
                rtol=0.0,
                atol=0.0,
            )
            np.testing.assert_allclose(part.uv, source.uv, rtol=0.0, atol=0.0)
            pixels = np.asarray(part.base_color)
            self.assertEqual(
                tuple(pixels[0, 0]), self.expected_colors[part.name]
            )

    def test_validation_failure_preserves_previous_destination(self):
        from nb_code import full_scene_texture

        self.destination.write_bytes(b"previous valid generation")
        with mock.patch.object(
            full_scene_texture,
            "validate_merged_scene",
            side_effect=ValueError("injected validation failure"),
        ):
            with self.assertRaisesRegex(ValueError, "injected"):
                full_scene_texture.merge_textured_chunks(
                    tuple(self.chunk_paths),
                    self.chunk_paths,
                    self.destination,
                )

        self.assertEqual(
            self.destination.read_bytes(), b"previous valid generation"
        )
        self.assertEqual(
            sorted(path.name for path in self.root.iterdir()),
            ["chunk_000.glb", "chunk_002.glb", "scene_region_textured.glb"],
        )

    def test_chunk_names_are_sorted_by_numeric_index(self):
        from nb_code.full_scene_texture import sort_chunk_names

        self.assertEqual(
            sort_chunk_names(("chunk_1000", "chunk_999", "chunk_007")),
            ("chunk_007", "chunk_999", "chunk_1000"),
        )
        with self.assertRaisesRegex(ValueError, "chunk name"):
            sort_chunk_names(("chunk_7",))

    def test_expected_count_or_prepublish_failure_preserves_destination(self):
        from nb_code.full_scene_texture import merge_textured_chunks

        self.destination.write_bytes(b"previous")
        with self.assertRaisesRegex(ValueError, "expected geometry totals"):
            merge_textured_chunks(
                tuple(self.chunk_paths),
                self.chunk_paths,
                self.destination,
                expected_vertex_count=999,
                expected_face_count=2,
            )
        self.assertEqual(self.destination.read_bytes(), b"previous")

        def reject_publish():
            raise RuntimeError("artifacts changed before publication")

        with self.assertRaisesRegex(RuntimeError, "artifacts changed"):
            merge_textured_chunks(
                tuple(self.chunk_paths),
                self.chunk_paths,
                self.destination,
                expected_vertex_count=6,
                expected_face_count=2,
                pre_publish_validator=reject_publish,
            )
        self.assertEqual(self.destination.read_bytes(), b"previous")


class FullSceneOrchestrationTests(unittest.TestCase):
    def setUp(self):
        from nb_code.full_scene_texture import FullSceneConfig

        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.scene_dir = self.root / "scene"
        self.output_dir = self.root / "full"
        self.scene_dir.mkdir()
        for name in ("scene.glb", "cameras.json"):
            (self.scene_dir / name).write_bytes(b"fixture")
        (self.scene_dir / "chunk_transforms.json").write_text(
            json.dumps({"chunks": [{"index": 0}, {"index": 1}]}),
            encoding="utf-8",
        )
        self.python = self.root / "python"
        self.python.write_text("#!/bin/sh\n", encoding="utf-8")
        self.config = FullSceneConfig(
            scene_dir=self.scene_dir,
            output_dir=self.output_dir,
            python=self.python,
            atlas_size=4,
        )
        self.input_summary = {"scene_glb": {"sha256": "1" * 64}}
        self.reports = {
            name: self._report(name, index)
            for index, name in enumerate(("chunk_000", "chunk_001"))
        }
        for name, report in self.reports.items():
            chunk_dir = self.output_dir / "chunks" / name
            chunk_dir.mkdir(parents=True)
            (chunk_dir / f"{name}_bake_report.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
            (chunk_dir / f"{name}_best_view_textured.glb").write_bytes(
                b"chunk"
            )
        self.merged_path = self.output_dir / "scene_region_textured.glb"

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def _report(name, index):
        return {
            "requested_part_name": name,
            "selected": {
                "vertex_count": 10 + index,
                "face_count": 20 + index,
            },
            "observed_faces": {"count": 5 + index, "ratio": 0.25},
            "atlas_covered_texels": {
                "count": 160 + index,
                "ratio": 0.5,
            },
            "covered_texel_provenance": {
                "direct_projected": {"count": 100 + index},
                "padding_filled": {"count": 10 + index},
                "unchanged_original_fallback": {"count": 50 + index},
            },
            "gutter_filled": {"count": 30 + index},
            "region_selection": {
                "region_count": 3 + index,
                "selected_region_count": 2,
                "rejected_region_count": 1 + index,
            },
            "projected_camera_switches": {
                "horizontal": {"rate": 0.01 + index * 0.001},
                "vertical": {"rate": 0.02 + index * 0.001},
            },
            "prepublication_seconds": 1.5 + index,
        }

    def _merge_result(self):
        from nb_code.full_scene_texture import MergeResult

        self.merged_path.parent.mkdir(parents=True, exist_ok=True)
        self.merged_path.write_bytes(b"merged")
        return MergeResult(
            path=self.merged_path,
            chunk_names=("chunk_000", "chunk_001"),
            geometry_count=2,
            vertex_count=21,
            face_count=41,
            size_bytes=6,
            sha256="a" * 64,
        )

    def test_resume_reuses_valid_chunk_and_recomputes_invalid_chunk(self):
        from nb_code import full_scene_texture

        validations = (
            full_scene_texture.ChunkValidation(
                True, "validated", self.reports["chunk_000"]
            ),
            full_scene_texture.ChunkValidation(False, "stale atlas_size"),
            full_scene_texture.ChunkValidation(
                True, "validated", self.reports["chunk_001"]
            ),
        )
        with mock.patch.object(
            full_scene_texture,
            "build_current_input_summary",
            return_value=self.input_summary,
        ), mock.patch.object(
            full_scene_texture, "validate_scene_chunk_names"
        ), mock.patch.object(
            full_scene_texture,
            "validate_resumable_chunk",
            side_effect=validations,
        ) as validate, mock.patch.object(
            full_scene_texture, "_run_bake_process", return_value=None
        ) as run_bake, mock.patch.object(
            full_scene_texture, "write_chunk_completion_marker"
        ), mock.patch.object(
            full_scene_texture,
            "merge_textured_chunks",
            return_value=self._merge_result(),
        ) as merge:
            result = full_scene_texture.run_full_scene(
                self.config, stream=io.StringIO()
            )

        self.assertEqual(result, 0)
        self.assertEqual(validate.call_count, 3)
        run_bake.assert_called_once()
        self.assertIn(
            "chunk_001", run_bake.call_args.args[0]
        )
        merge.assert_called_once()
        report = json.loads(
            (self.output_dir / "full_scene_report.json").read_text()
        )
        self.assertEqual(
            [item["status"] for item in report["chunks"]],
            ["reused", "recomputed"],
        )
        self.assertEqual(report["aggregate"]["vertex_count"], 21)
        self.assertEqual(report["aggregate"]["face_count"], 41)
        self.assertEqual(report["aggregate"]["direct_projected"], 201)
        self.assertEqual(report["aggregate"]["padding_filled"], 21)
        self.assertEqual(report["aggregate"]["gutter_filled"], 61)
        self.assertEqual(
            report["aggregate"]["unchanged_original_fallback"], 101
        )
        self.assertEqual(report["merge"]["sha256"], "a" * 64)
        first_chunk = report["chunks"][0]
        self.assertEqual(first_chunk["atlas_covered_texels"]["count"], 160)
        self.assertEqual(
            set(first_chunk["outputs"]),
            {
                "atlas",
                "source_camera",
                "gutter_fill",
                "textured_glb",
                "report",
                "region_ids",
                "region_camera",
            },
        )
        self.assertIn("chunk_000", (self.output_dir / "run.log").read_text())

    def test_force_recomputes_every_chunk_without_initial_resume_checks(self):
        from dataclasses import replace
        from nb_code import full_scene_texture

        config = replace(self.config, mode="force")
        validations = tuple(
            full_scene_texture.ChunkValidation(
                True, "validated", self.reports[name]
            )
            for name in ("chunk_000", "chunk_001")
        )
        with mock.patch.object(
            full_scene_texture,
            "build_current_input_summary",
            return_value=self.input_summary,
        ), mock.patch.object(
            full_scene_texture, "validate_scene_chunk_names"
        ), mock.patch.object(
            full_scene_texture,
            "validate_resumable_chunk",
            side_effect=validations,
        ) as validate, mock.patch.object(
            full_scene_texture, "_run_bake_process", return_value=None
        ) as run_bake, mock.patch.object(
            full_scene_texture, "write_chunk_completion_marker"
        ), mock.patch.object(
            full_scene_texture,
            "merge_textured_chunks",
            return_value=self._merge_result(),
        ):
            full_scene_texture.run_full_scene(config, stream=io.StringIO())

        self.assertEqual(run_bake.call_count, 2)
        self.assertEqual(validate.call_count, 2)

    def test_bake_failure_stops_later_chunks_and_prevents_merge(self):
        from nb_code import full_scene_texture

        with mock.patch.object(
            full_scene_texture,
            "build_current_input_summary",
            return_value=self.input_summary,
        ), mock.patch.object(
            full_scene_texture, "validate_scene_chunk_names"
        ), mock.patch.object(
            full_scene_texture,
            "validate_resumable_chunk",
            return_value=full_scene_texture.ChunkValidation(False, "missing"),
        ), mock.patch.object(
            full_scene_texture,
            "_run_bake_process",
            side_effect=RuntimeError("injected bake failure"),
        ) as run_bake, mock.patch.object(
            full_scene_texture, "merge_textured_chunks"
        ) as merge:
            with self.assertRaisesRegex(RuntimeError, "injected"):
                full_scene_texture.run_full_scene(
                    self.config, stream=io.StringIO()
                )

        run_bake.assert_called_once()
        merge.assert_not_called()
        self.assertFalse(
            (self.output_dir / "full_scene_report.json").exists()
        )

    def test_input_change_before_merge_prevents_publication(self):
        from nb_code import full_scene_texture

        changed_inputs = {"scene_glb": {"sha256": "9" * 64}}
        validations = tuple(
            full_scene_texture.ChunkValidation(
                True, "validated", self.reports[name]
            )
            for name in ("chunk_000", "chunk_001")
        )
        with mock.patch.object(
            full_scene_texture,
            "validate_scene_chunk_names",
        ), mock.patch.object(
            full_scene_texture,
            "build_current_input_summary",
            side_effect=(self.input_summary, changed_inputs),
        ), mock.patch.object(
            full_scene_texture,
            "validate_resumable_chunk",
            side_effect=validations,
        ), mock.patch.object(
            full_scene_texture, "merge_textured_chunks"
        ) as merge:
            with self.assertRaisesRegex(RuntimeError, "inputs changed"):
                full_scene_texture.run_full_scene(
                    self.config, stream=io.StringIO()
                )

        merge.assert_not_called()

    def test_summary_failure_happens_before_merged_glb_publication(self):
        from nb_code import full_scene_texture

        validations = tuple(
            full_scene_texture.ChunkValidation(
                True, "validated", self.reports[name]
            )
            for name in ("chunk_000", "chunk_001")
        )
        with mock.patch.object(
            full_scene_texture, "validate_scene_chunk_names"
        ), mock.patch.object(
            full_scene_texture,
            "build_current_input_summary",
            return_value=self.input_summary,
        ), mock.patch.object(
            full_scene_texture,
            "validate_resumable_chunk",
            side_effect=validations,
        ), mock.patch.object(
            full_scene_texture,
            "_chunk_summary",
            side_effect=ValueError("injected summary failure"),
        ), mock.patch.object(
            full_scene_texture, "merge_textured_chunks"
        ) as merge:
            with self.assertRaisesRegex(ValueError, "injected summary"):
                full_scene_texture.run_full_scene(
                    self.config, stream=io.StringIO()
                )

        merge.assert_not_called()

    def test_merge_revalidates_completion_markers_inside_publication(self):
        from nb_code import full_scene_texture

        validations = tuple(
            full_scene_texture.ChunkValidation(
                True, "validated", self.reports[name]
            )
            for name in ("chunk_000", "chunk_001")
        )
        merge_result = self._merge_result()

        def merge_with_callback(*args, **kwargs):
            kwargs["pre_publish_validator"]()
            return merge_result

        with mock.patch.object(
            full_scene_texture, "validate_scene_chunk_names"
        ), mock.patch.object(
            full_scene_texture,
            "build_current_input_summary",
            return_value=self.input_summary,
        ), mock.patch.object(
            full_scene_texture,
            "validate_resumable_chunk",
            side_effect=validations,
        ), mock.patch.object(
            full_scene_texture,
            "validate_completion_markers",
        ) as validate_markers, mock.patch.object(
            full_scene_texture,
            "merge_textured_chunks",
            side_effect=merge_with_callback,
        ):
            full_scene_texture.run_full_scene(
                self.config, stream=io.StringIO()
            )

        validate_markers.assert_called_once_with(
            self.config,
            ("chunk_000", "chunk_001"),
            self.input_summary,
        )

    def test_output_lock_rejects_concurrent_run(self):
        from nb_code.full_scene_texture import OutputRunLock

        lock_path = self.root / "run.lock"
        with OutputRunLock(lock_path):
            with self.assertRaisesRegex(RuntimeError, "already active"):
                with OutputRunLock(lock_path):
                    pass

    def test_logger_writes_same_child_line_to_stream_and_file(self):
        from nb_code.full_scene_texture import RunLogger

        stream = io.StringIO()
        path = self.root / "run.log"
        with RunLogger(path, stream) as logger:
            logger.write("camera 1/52 visible_faces=123")

        self.assertIn("camera 1/52", stream.getvalue())
        self.assertIn("camera 1/52", path.read_text())

    def test_interrupt_terminates_running_bake_process(self):
        from nb_code import full_scene_texture

        process = mock.Mock()
        process.stdout = mock.Mock()
        process.stdout.__iter__ = mock.Mock(side_effect=KeyboardInterrupt)
        logger = mock.Mock()
        with mock.patch.object(
            full_scene_texture.subprocess, "Popen", return_value=process
        ):
            with self.assertRaises(KeyboardInterrupt):
                full_scene_texture._run_bake_process(("python", "bake"), logger)

        process.terminate.assert_called_once()
        process.wait.assert_called()


class FullSceneShellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = (
            Path(__file__).parents[2]
            / "01_全场景区域一致纹理烘焙与合并.sh"
        )

    def test_shell_has_valid_syntax_and_is_executable(self):
        result = subprocess.run(
            ["bash", "-n", str(self.script)],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.script.stat().st_mode & 0o111)

    def test_help_works_outside_repository_and_is_chinese(self):
        result = subprocess.run(
            [str(self.script), "--help"],
            cwd="/tmp",
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("全场景区域一致纹理烘焙与合并", result.stdout)
        for option in (
            "--scene-dir",
            "--output-dir",
            "--resume",
            "--force",
            "--dry-run",
        ):
            self.assertIn(option, result.stdout)


if __name__ == "__main__":
    unittest.main()
