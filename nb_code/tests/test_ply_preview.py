"""Tests for the production-scale quick PLY preview path."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from plyfile import PlyData
from trimesh.visual.material import PBRMaterial

from nb_code.texture_projection.ply_preview import (
    build_compact_scene_arrays,
    color_vertices_from_assignments,
    face_assignments_to_vertex_assignments,
    glb_zup_to_original_world,
    iter_camera_face_observations,
    quick_best_view_assignments,
    select_scene_parts,
    write_binary_vertex_color_ply,
    write_quick_preview_report,
)
from nb_code.texture_projection.types import Camera, CameraBundle, GeometryPart, LoadedScene


def _part(
    name: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    image: Image.Image,
    vertex_offset: int,
    face_offset: int,
) -> GeometryPart:
    return GeometryPart(
        name=name,
        vertices_world=vertices,
        faces=faces,
        normals_world=np.tile([[0.0, 0.0, 1.0]], (len(vertices), 1)),
        uv=uv,
        material=PBRMaterial(baseColorTexture=image),
        base_color=image.convert("RGBA"),
        vertex_offset=vertex_offset,
        face_offset=face_offset,
    )


class CompactSceneTests(unittest.TestCase):
    def test_glb_zup_coordinates_convert_to_original_world_without_mutation(self) -> None:
        vertices_glb = np.array(
            [[1.0, 3.0, -2.0], [-4.0, 6.0, -5.0]], dtype=np.float32
        )
        original = vertices_glb.copy()

        vertices_world = glb_zup_to_original_world(vertices_glb)

        np.testing.assert_array_equal(
            vertices_world,
            [[1.0, 2.0, 3.0], [-4.0, 5.0, 6.0]],
        )
        np.testing.assert_array_equal(vertices_glb, original)
        self.assertEqual(vertices_world.dtype, np.float32)

    def test_stable_part_offsets_and_compact_dtypes(self) -> None:
        first = _part(
            "first",
            np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=np.float64),
            np.array([[0, 1, 2]], dtype=np.int64),
            np.zeros((3, 2)),
            Image.new("RGBA", (1, 1), (10, 20, 30, 255)),
            0,
            0,
        )
        second = _part(
            "second",
            np.array([[2, 0, 1], [3, 0, 1], [2, 1, 1]], dtype=np.float64),
            np.array([[0, 2, 1]], dtype=np.int64),
            np.zeros((3, 2)),
            Image.new("RGBA", (1, 1), (40, 50, 60, 255)),
            3,
            1,
        )
        scene = LoadedScene(Path("synthetic.glb"), trimesh.Scene(), (first, second), 6, 2)

        vertices, faces, colors = build_compact_scene_arrays(scene)

        self.assertEqual(vertices.dtype, np.float32)
        self.assertEqual(faces.dtype, np.int32)
        self.assertEqual(colors.dtype, np.uint8)
        np.testing.assert_array_equal(vertices[:3], first.vertices_world)
        np.testing.assert_array_equal(vertices[3:], second.vertices_world)
        np.testing.assert_array_equal(faces, [[0, 1, 2], [3, 5, 4]])

    def test_fallback_colors_flip_uv_v_to_image_rows(self) -> None:
        texture = Image.new("RGBA", (2, 2))
        texture.putdata(
            [
                (255, 0, 0, 255),
                (0, 255, 0, 255),
                (0, 0, 255, 255),
                (255, 255, 255, 255),
            ]
        )
        part = _part(
            "uv",
            np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype=np.float64),
            np.array([[0, 1, 2]], dtype=np.int64),
            np.array([[0, 1], [1, 1], [0, 0]], dtype=np.float64),
            texture,
            0,
            0,
        )
        scene = LoadedScene(Path("uv.glb"), trimesh.Scene(), (part,), 3, 1)

        _, _, colors = build_compact_scene_arrays(scene)

        np.testing.assert_array_equal(
            colors,
            [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        )


class ScenePartSelectionTests(unittest.TestCase):
    @staticmethod
    def _scene_with_names(names: tuple[str, ...]) -> LoadedScene:
        parts = []
        vertex_offset = 0
        face_offset = 0
        for index, name in enumerate(names):
            vertices = np.array(
                [[index, 0, 1], [index + 1, 0, 1], [index, 1, 1]],
                dtype=np.float64,
            )
            parts.append(
                _part(
                    name,
                    vertices,
                    np.array([[0, 1, 2]], dtype=np.int64),
                    np.zeros((3, 2)),
                    Image.new("RGBA", (1, 1), (index, index, index, 255)),
                    vertex_offset,
                    face_offset,
                )
            )
            vertex_offset += 3
            face_offset += 1
        return LoadedScene(
            Path("parts.glb"),
            trimesh.Scene(),
            tuple(parts),
            vertex_offset,
            face_offset,
        )

    def test_selects_only_exact_part_name(self) -> None:
        scene = self._scene_with_names(("chunk_007_extra", "chunk_007", "chunk_008"))

        selected = select_scene_parts(scene, "chunk_007")

        self.assertEqual([part.name for part in selected.parts], ["chunk_007"])
        self.assertEqual((selected.vertex_count, selected.face_count), (3, 1))

    def test_missing_part_name_raises_clear_error(self) -> None:
        scene = self._scene_with_names(("chunk_006", "chunk_008"))

        with self.assertRaisesRegex(ValueError, "chunk_007.*not found"):
            select_scene_parts(scene, "chunk_007")

    def test_duplicate_instances_keep_order_and_rebase_offsets(self) -> None:
        scene = self._scene_with_names(
            ("chunk_007", "other", "chunk_007", "chunk_007")
        )

        selected = select_scene_parts(scene, "chunk_007")
        vertices, faces, _ = build_compact_scene_arrays(selected)

        self.assertEqual(len(selected.parts), 3)
        self.assertEqual(
            [(part.vertex_offset, part.face_offset) for part in selected.parts],
            [(0, 0), (3, 1), (6, 2)],
        )
        self.assertEqual((selected.vertex_count, selected.face_count), (9, 3))
        self.assertEqual(vertices.shape, (9, 3))
        np.testing.assert_array_equal(faces, [[0, 1, 2], [3, 4, 5], [6, 7, 8]])


class FaceToVertexTests(unittest.TestCase):
    def test_highest_score_wins_and_face_index_breaks_ties(self) -> None:
        faces = np.array([[0, 1, 2], [1, 2, 3], [0, 3, 4]], dtype=np.int32)
        face_camera = np.array([7, 8, 9], dtype=np.int32)
        face_score = np.array([2.0, 3.0, 2.0], dtype=np.float32)

        camera, score = face_assignments_to_vertex_assignments(
            faces, face_camera, face_score, vertex_count=6, face_chunk=1
        )

        np.testing.assert_array_equal(camera, [7, 8, 8, 8, 9, -1])
        np.testing.assert_array_equal(score, [2.0, 3.0, 3.0, 3.0, 2.0, 0.0])

    def test_face_chunk_size_does_not_change_results(self) -> None:
        faces = np.array(
            [[0, 1, 2], [2, 3, 4], [0, 4, 5], [1, 3, 5]], dtype=np.int32
        )
        cameras = np.array([4, 3, 2, 1], dtype=np.int32)
        scores = np.array([1.0, 5.0, 5.0, 5.0], dtype=np.float32)

        one = face_assignments_to_vertex_assignments(
            faces, cameras, scores, vertex_count=6, face_chunk=1
        )
        all_at_once = face_assignments_to_vertex_assignments(
            faces, cameras, scores, vertex_count=6, face_chunk=100
        )

        np.testing.assert_array_equal(one[0], all_at_once[0])
        np.testing.assert_array_equal(one[1], all_at_once[1])


class BinaryPlyTests(unittest.TestCase):
    def test_binary_roundtrip_preserves_geometry_and_colors(self) -> None:
        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        colors = np.array(
            [[255, 0, 0], [0, 255, 0], [0, 0, 255], [9, 8, 7]],
            dtype=np.uint8,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mesh.ply"

            write_binary_vertex_color_ply(
                path, vertices, faces, colors, vertex_chunk=2, face_chunk=1
            )
            ply = PlyData.read(path)

            self.assertEqual(ply.text, False)
            self.assertEqual(ply.byte_order, "<")
            self.assertEqual(ply["vertex"].count, 4)
            self.assertEqual(ply["face"].count, 2)
            np.testing.assert_array_equal(ply["vertex"]["red"], colors[:, 0])
            np.testing.assert_array_equal(ply["vertex"]["green"], colors[:, 1])
            np.testing.assert_array_equal(ply["vertex"]["blue"], colors[:, 2])
            np.testing.assert_array_equal(
                np.stack(ply["face"]["vertex_indices"]), faces
            )

    def test_atomic_write_leaves_no_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "mesh.ply"
            write_binary_vertex_color_ply(
                path,
                np.zeros((3, 3), dtype=np.float32),
                np.array([[0, 1, 2]], dtype=np.int32),
                np.zeros((3, 3), dtype=np.uint8),
            )

            self.assertEqual([item.name for item in root.iterdir()], ["mesh.ply"])


class VertexColorTests(unittest.TestCase):
    def test_samples_assigned_valid_vertices_and_preserves_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "view.png"
            image = Image.new("RGB", (2, 2))
            image.putdata([(10, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120)])
            image.save(image_path)
            camera = Camera(
                0,
                image_path,
                np.array([[0.5, 0, 0.5], [0, 0.5, 0.5], [0, 0, 1.0]]),
                np.eye(4),
                2,
                2,
            )
            bundle = CameraBundle((camera,), np.eye(4))
            vertices = np.array(
                [[-1, -1, 1], [0, 0, 1], [0, 0, -1], [5, 5, 1]],
                dtype=np.float32,
            )
            assignments = np.array([0, 0, 0, 0], dtype=np.int32)
            fallback = np.array(
                [[1, 2, 3], [4, 5, 6], [7, 8, 9], [11, 12, 13]], dtype=np.uint8
            )

            colors = color_vertices_from_assignments(
                vertices, assignments, fallback, bundle, vertex_chunk=1
            )

        np.testing.assert_array_equal(
            colors,
            [[10, 20, 30], [100, 110, 120], [7, 8, 9], [11, 12, 13]],
        )


class QuickBestViewCudaTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_tiny_scene_assigns_visible_face_and_reports_progress(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "edge.png"
            pixels = np.zeros((32, 32, 3), dtype=np.uint8)
            pixels[:, 16:] = 255
            Image.fromarray(pixels, mode="RGB").save(image_path)
            part = _part(
                "triangle",
                np.array(
                    [[-0.5, -0.5, 2.0], [0.5, -0.5, 2.0], [0.0, 0.5, 2.0]],
                    dtype=np.float64,
                ),
                np.array([[0, 1, 2]], dtype=np.int64),
                np.zeros((3, 2)),
                Image.new("RGBA", (1, 1), (1, 2, 3, 255)),
                0,
                0,
            )
            scene = LoadedScene(
                Path("tiny.glb"), trimesh.Scene(), (part,), 3, 1
            )
            camera = Camera(
                0,
                image_path,
                np.array([[1.0, 0, 0.5], [0, 1.0, 0.5], [0, 0, 1.0]]),
                np.eye(4),
                32,
                32,
            )
            bundle = CameraBundle((camera,), np.eye(4))
            progress = []

            vertices, faces, fallback = build_compact_scene_arrays(scene)
            del fallback
            observations = list(
                iter_camera_face_observations(
                    vertices,
                    faces,
                    bundle,
                    raster_size=32,
                    max_cameras=1,
                    near=0.01,
                    far=100.0,
                    device="cuda",
                )
            )

            best_camera, best_score = quick_best_view_assignments(
                scene,
                bundle,
                raster_size=32,
                max_cameras=1,
                near=0.01,
                far=100.0,
                device="cuda",
                progress=progress.append,
            )

        np.testing.assert_array_equal(best_camera, [0])
        self.assertEqual([item.camera_id for item in observations], [0])
        np.testing.assert_array_equal(observations[0].visible_face_ids, [0])
        self.assertEqual(observations[0].visible_face_ids.dtype, np.int32)
        self.assertEqual(observations[0].face_scores.dtype, np.float32)
        self.assertFalse(observations[0].visible_face_ids.flags.writeable)
        self.assertFalse(observations[0].face_scores.flags.writeable)
        self.assertGreater(float(observations[0].face_scores[0]), 0.0)
        self.assertGreater(float(best_score[0]), 0.0)
        self.assertEqual(progress[0]["camera_number"], 1)
        self.assertEqual(progress[0]["visible_faces"], 1)
        self.assertEqual(progress[0]["improved_assignments"], 1)


class QuickPreviewReportTests(unittest.TestCase):
    def test_atomic_json_write_has_no_temporary_artifact(self) -> None:
        report = {
            "scene": {"vertex_count": 3, "face_count": 1},
            "cameras_considered": 1,
            "limitations": ["diagnostic vertex colors"],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "quick_preview_report.json"

            write_quick_preview_report(path, report)

            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), report)
            self.assertEqual(
                [item.name for item in root.iterdir()],
                ["quick_preview_report.json"],
            )


class QuickPreviewCliTests(unittest.TestCase):
    def test_quick_preview_help_lists_required_controls(self) -> None:
        script = Path(__file__).parents[1] / "project_texture.py"
        result = subprocess.run(
            [sys.executable, str(script), "quick-preview", "--help"],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in (
            "--scene-dir",
            "--output-dir",
            "--part-name",
            "--raster-size",
            "--max-cameras",
            "--near",
            "--far",
            "--device",
            "--face-chunk",
            "--vertex-chunk",
        ):
            self.assertIn(flag, result.stdout)

    def test_quick_preview_defaults_to_chunk_007(self) -> None:
        from nb_code.project_texture import _build_parser

        arguments = _build_parser().parse_args(
            ["quick-preview", "--scene-dir", "scene", "--output-dir", "output"]
        )

        self.assertEqual(arguments.part_name, "chunk_007")
        self.assertEqual(arguments.scene_frame, "glb-zup")


if __name__ == "__main__":
    unittest.main()
