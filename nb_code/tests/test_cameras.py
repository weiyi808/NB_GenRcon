import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from nb_code.texture_projection.cameras import (
    filter_camera_bundle,
    load_camera_bundle,
    project_world_points,
)
from nb_code.texture_projection.types import Camera, CameraBundle, finite_matrix


class CameraContractTest(unittest.TestCase):
    @staticmethod
    def _camera_entry(image_name, intrinsics=None, extrinsics=None):
        return {
            "img_path": image_name,
            "intrinsics": (
                np.eye(3).tolist() if intrinsics is None else intrinsics
            ),
            "extrinsics_c0": (
                np.eye(4).tolist() if extrinsics is None else extrinsics
            ),
        }

    @staticmethod
    def _write_inputs(root, scene, chunks):
        camera_json = root / "cameras.json"
        transform_json = root / "chunk_transforms.json"
        camera_json.write_text(json.dumps({"scene": scene}), encoding="utf-8")
        transform_json.write_text(json.dumps({"chunks": chunks}), encoding="utf-8")
        return camera_json, transform_json

    def test_projects_world_points_in_camera_after_chunk_zero_transform(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "view.png"
            Image.new("RGB", (200, 100)).save(image_path)
            intrinsics = [
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
                [0.0, 0.0, 1.0],
            ]
            camera_rotation = [
                [0.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
            world_to_chunk0 = np.eye(4)
            world_to_chunk0[0, 3] = 1.0
            camera_json, transform_json = self._write_inputs(
                root,
                [self._camera_entry(image_path.name, intrinsics, camera_rotation)],
                [
                    {
                        "index": 0,
                        "M_original_to_chunk": world_to_chunk0.tolist(),
                    }
                ],
            )

            bundle = load_camera_bundle(camera_json, transform_json)
            uv, depth = project_world_points(
                np.array([[0.0, 0.0, 2.0]]),
                bundle.cameras[0],
                bundle.world_to_chunk0,
            )

            # Chunk translation gives (1, 0, 2), then camera rotation gives (0, 1, 2).
            np.testing.assert_allclose(uv, [[100.0, 75.0]])
            np.testing.assert_allclose(depth, [2.0])

    def test_missing_camera_image_names_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            missing_name = "missing-view.png"
            camera_json, transform_json = self._write_inputs(
                root,
                [self._camera_entry(missing_name)],
                [{"index": 0, "M_original_to_chunk": np.eye(4).tolist()}],
            )

            with self.assertRaisesRegex(FileNotFoundError, missing_name):
                load_camera_bundle(camera_json, transform_json)

    def test_corrupt_camera_image_error_contains_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "truncated.png"
            Image.new("RGB", (64, 64), "red").save(image_path)
            image_path.write_bytes(image_path.read_bytes()[:50])
            camera_json, transform_json = self._write_inputs(
                root,
                [self._camera_entry(image_path.name)],
                [{"index": 0, "M_original_to_chunk": np.eye(4).tolist()}],
            )

            with self.assertRaises(OSError) as context:
                load_camera_bundle(camera_json, transform_json)
            self.assertIn(str(image_path), str(context.exception))

    def test_rejects_empty_scene(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            camera_json, transform_json = self._write_inputs(
                root,
                [],
                [{"index": 0, "M_original_to_chunk": np.eye(4).tolist()}],
            )

            with self.assertRaisesRegex(ValueError, "nonempty"):
                load_camera_bundle(camera_json, transform_json)

    def test_rejects_missing_chunk_zero(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "view.png"
            Image.new("RGB", (8, 8)).save(image_path)
            camera_json, transform_json = self._write_inputs(
                root,
                [self._camera_entry(image_path.name)],
                [{"index": 1, "M_original_to_chunk": np.eye(4).tolist()}],
            )

            with self.assertRaisesRegex(ValueError, "chunk index 0"):
                load_camera_bundle(camera_json, transform_json)

    def test_rejects_malformed_matrix_shape(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            finite_matrix(np.zeros((3, 2)), (3, 3), "intrinsics")

    def test_rejects_nonfinite_matrix_values(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite"):
                    finite_matrix([[value]], (1, 1), "matrix")

    def test_frozen_calibration_matrices_are_owned_and_read_only(self):
        intrinsics = np.eye(3)
        extrinsics = np.eye(4)
        world_to_chunk0 = np.eye(4)
        camera = Camera(0, Path("view.png"), intrinsics, extrinsics, 8, 8)
        bundle = CameraBundle((camera,), world_to_chunk0)

        for stored, source in (
            (camera.intrinsics_norm, intrinsics),
            (camera.extrinsics_c0, extrinsics),
            (bundle.world_to_chunk0, world_to_chunk0),
        ):
            self.assertTrue(stored.flags.owndata)
            self.assertFalse(stored.flags.writeable)
            self.assertFalse(np.shares_memory(stored, source))
            with self.assertRaises(ValueError):
                stored[0, 0] = 2.0

        intrinsics[0, 0] = 3.0
        extrinsics[0, 0] = 3.0
        world_to_chunk0[0, 0] = 3.0
        self.assertEqual(camera.intrinsics_norm[0, 0], 1.0)
        self.assertEqual(camera.extrinsics_c0[0, 0], 1.0)
        self.assertEqual(bundle.world_to_chunk0[0, 0], 1.0)

    def test_camera_dataclasses_use_identity_equality(self):
        camera_a = Camera(0, Path("view.png"), np.eye(3), np.eye(4), 8, 8)
        camera_b = Camera(0, Path("view.png"), np.eye(3), np.eye(4), 8, 8)
        bundle_a = CameraBundle((camera_a,), np.eye(4))
        bundle_b = CameraBundle((camera_a,), np.eye(4))

        self.assertNotEqual(camera_a, camera_b)
        self.assertNotEqual(bundle_a, bundle_b)

    def test_filter_camera_bundle_selects_exact_indices_in_bundle_order(self):
        cameras = tuple(
            Camera(index, Path(f"view-{index}.png"), np.eye(3), np.eye(4), 8, 8)
            for index in (0, 1, 3)
        )
        bundle = CameraBundle(cameras, np.eye(4))

        filtered = filter_camera_bundle(bundle, (3, 1))

        self.assertEqual([camera.index for camera in filtered.cameras], [1, 3])
        self.assertEqual([camera.index for camera in bundle.cameras], [0, 1, 3])
        np.testing.assert_array_equal(filtered.world_to_chunk0, bundle.world_to_chunk0)
        self.assertIs(filter_camera_bundle(bundle, None), bundle)

    def test_filter_camera_bundle_rejects_invalid_indices(self):
        bundle = CameraBundle(
            (
                Camera(0, Path("view-0.png"), np.eye(3), np.eye(4), 8, 8),
                Camera(3, Path("view-3.png"), np.eye(3), np.eye(4), 8, 8),
            ),
            np.eye(4),
        )

        cases = (
            ((3, 3), "unique"),
            ((2,), "not present"),
            ((-1,), "nonnegative"),
            ((True,), "nonnegative"),
            ((), "not be empty"),
        )
        for indices, message in cases:
            with self.subTest(indices=indices):
                with self.assertRaisesRegex(ValueError, message):
                    filter_camera_bundle(bundle, indices)


if __name__ == "__main__":
    unittest.main()
