import tempfile
import unittest
from pathlib import Path

import torch

from genrecon.observation_texture.cache import (
    ObservationTextureSample,
    build_six_neighbor_edges,
    load_observation_texture_sample,
    save_observation_texture_sample,
)


class ObservationTextureCacheTests(unittest.TestCase):
    def make_sample(self) -> ObservationTextureSample:
        return ObservationTextureSample(
            coords=torch.tensor(
                [[0, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=torch.int32
            ),
            generated_rgb=torch.full((3, 3), 0.25),
            observed_rgb=torch.tensor(
                [
                    [[0.75, 0.75, 0.75], [0.50, 0.50, 0.50]],
                    [[0.75, 0.75, 0.75], [0.00, 0.00, 0.00]],
                    [[0.00, 0.00, 0.00], [0.00, 0.00, 0.00]],
                ],
                dtype=torch.float32,
            ),
            reliability=torch.tensor(
                [
                    [[1.0] * 4, [1.0] * 4],
                    [[1.0] * 4, [0.0] * 4],
                    [[0.0] * 4, [0.0] * 4],
                ],
                dtype=torch.float32,
            ),
            observation_mask=torch.tensor(
                [[1, 1], [1, 0], [0, 0]], dtype=torch.bool
            ),
            target_rgb=torch.full((3, 3), 0.5),
            target_mask=torch.tensor([1, 1, 0], dtype=torch.bool),
            edges=torch.tensor([[0, 1]], dtype=torch.int64),
            camera_ids=torch.tensor([3, 7], dtype=torch.int32),
        )

    def test_round_trip_preserves_validated_tensors(self) -> None:
        sample = self.make_sample()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "chunk_007.pt"
            save_observation_texture_sample(path, sample)
            loaded = load_observation_texture_sample(path)
        self.assertTrue(torch.equal(loaded.coords, sample.coords))
        self.assertTrue(torch.equal(loaded.observation_mask, sample.observation_mask))
        self.assertFalse(loaded.generated_rgb.requires_grad)

    def test_edges_only_join_axis_aligned_neighbors(self) -> None:
        coords = torch.tensor(
            [[0, 0, 0], [1, 0, 0], [1, 1, 0], [3, 0, 0]],
            dtype=torch.int32,
        )
        edges = build_six_neighbor_edges(coords)
        self.assertEqual(
            {tuple(edge) for edge in edges.tolist()}, {(0, 1), (1, 2)}
        )

    def test_rejects_observations_outside_zero_one(self) -> None:
        sample = self.make_sample()
        sample.observed_rgb[0, 0, 0] = 2.0
        with self.assertRaisesRegex(ValueError, "observed_rgb"):
            sample.validate()

    def test_rejects_nonzero_reliability_without_observation(self) -> None:
        sample = self.make_sample()
        sample.reliability[2, 0, 0] = 0.5
        with self.assertRaisesRegex(ValueError, "reliability"):
            sample.validate()


if __name__ == "__main__":
    unittest.main()
