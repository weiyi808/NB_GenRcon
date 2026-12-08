import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from nb_code.prepare_observation_texture_training_cache import (
    _digest_files,
    _resolve_camera_image_paths,
    _require_stable_digest,
    _sample_normalized_rgb,
    deterministic_view_split,
    normalized_voxel_centers,
    visibility_reliability,
)


class ObservationTextureCacheCliTests(unittest.TestCase):
    def test_camera_images_stay_under_root_and_affect_digest(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            image_root = Path(root) / "images"
            image_root.mkdir()
            image = image_root / "view.jpg"
            image.write_bytes(b"aaaa")
            original_stat = image.stat()
            cameras = {3: SimpleNamespace(image_path=image)}

            paths = _resolve_camera_image_paths(cameras, [3], image_root)
            first = _digest_files(paths)
            image.write_bytes(b"bbbb")
            os.utime(
                image,
                ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
            )
            second = _digest_files(paths)

            self.assertNotEqual(first, second)
            with self.assertRaisesRegex(RuntimeError, "changed"):
                _require_stable_digest(paths, first, "source images")
            outside = Path(root) / "outside.jpg"
            outside.write_bytes(b"data")
            with self.assertRaisesRegex(ValueError, "image root"):
                _resolve_camera_image_paths(
                    {4: SimpleNamespace(image_path=outside)}, [4], image_root
                )

    def test_normalized_rgb_sampling_clamps_float_roundoff(self) -> None:
        image = np.ones((2, 2, 3), dtype=np.float32)
        sampled = _sample_normalized_rgb(image, np.array([[0.1, 0.1]]))

        self.assertEqual(sampled.dtype, np.float32)
        self.assertTrue(np.all(sampled >= 0.0))
        self.assertTrue(np.all(sampled <= 1.0))

    def test_voxel_centers_include_half_cell_offset(self) -> None:
        centers = normalized_voxel_centers(
            torch.tensor([[0, 0, 0], [1, 0, 0]]),
            origin=torch.tensor([-0.5, -0.5, -0.5]),
            voxel_size=0.5,
        )
        torch.testing.assert_close(
            centers,
            torch.tensor(
                [[-0.25, -0.25, -0.25], [0.25, -0.25, -0.25]]
            ),
        )

    def test_split_is_disjoint_and_stable(self) -> None:
        condition, target = deterministic_view_split(
            np.arange(10), target_stride=5
        )
        self.assertEqual(target.tolist(), [0, 5])
        self.assertFalse(set(condition.tolist()) & set(target.tolist()))

    def test_depth_mismatch_disables_observation(self) -> None:
        reliability, mask = visibility_reliability(
            projected_depth=torch.tensor([1.0, 2.0]),
            rendered_depth=torch.tensor([1.01, 1.0]),
            border=torch.ones(2),
            sharpness=torch.ones(2),
            tolerance=0.05,
        )
        self.assertEqual(mask.tolist(), [True, False])
        self.assertEqual(reliability[1].tolist(), [0.0, 0.0, 0.0, 0.0])

    def test_split_rejects_one_view(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two"):
            deterministic_view_split(np.array([0]), target_stride=5)


if __name__ == "__main__":
    unittest.main()
