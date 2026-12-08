import tempfile
import unittest
from pathlib import Path

import torch

from genrecon.datasets.observation_texture_cache import (
    ObservationTextureCacheDataset,
)
from genrecon.observation_texture.cache import (
    ObservationTextureSample,
    save_observation_texture_sample,
    sha256_file,
)


class ObservationTextureDatasetTests(unittest.TestCase):
    def test_single_cache_file_loads_only_that_sample(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            self.write_sample(root_path, "chunk_001", 0.0)
            self.write_sample(root_path, "chunk_002", 0.1)
            first = root_path / "chunk_001.pt"

            dataset = ObservationTextureCacheDataset(str(first))

            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0]["sample_id"], "chunk_001")

    def test_required_metadata_rejects_missing_or_mismatched_cache(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            self.write_sample(root_path, "chunk_007", 0.0)
            sample_path = root_path / "chunk_007.pt"
            with self.assertRaisesRegex(ValueError, "metadata"):
                ObservationTextureCacheDataset(
                    str(sample_path), require_metadata=True
                )

            metadata_path = root_path / "chunk_007.metadata.json"
            metadata_path.write_text(
                json.dumps({"cache_digest": "0" * 64}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "digest"):
                ObservationTextureCacheDataset(
                    str(sample_path), require_metadata=True
                )

            metadata_path.write_text(
                json.dumps({"cache_digest": sha256_file(sample_path)}),
                encoding="utf-8",
            )
            dataset = ObservationTextureCacheDataset(
                str(sample_path), require_metadata=True
            )
            self.assertEqual(len(dataset), 1)

    def write_sample(self, root: Path, name: str, offset: float) -> None:
        sample = ObservationTextureSample(
            coords=torch.tensor(
                [[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=torch.int32
            ),
            generated_rgb=torch.full((3, 3), 0.2 + offset),
            observed_rgb=torch.full((3, 2, 3), 0.7),
            reliability=torch.ones(3, 2, 4),
            observation_mask=torch.ones(3, 2, dtype=torch.bool),
            target_rgb=torch.full((3, 3), 0.8),
            target_mask=torch.ones(3, dtype=torch.bool),
            edges=torch.tensor([[0, 1], [1, 2]], dtype=torch.int64),
            camera_ids=torch.tensor([1, 2], dtype=torch.int32),
        )
        save_observation_texture_sample(root / f"{name}.pt", sample)

    def test_loading_and_subsampling_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_sample(root, "chunk_007", 0.0)
            self.write_sample(root, "chunk_008", 0.1)
            dataset = ObservationTextureCacheDataset(
                str(root), max_points=2, seed=17
            )
            self.assertEqual(len(dataset), 2)
            first = dataset[0]
            self.assertEqual(first["generated_rgb"].shape, (2, 3))
            self.assertTrue((first["edges"] < 2).all())
            self.assertEqual(dataset[0]["coords"].tolist(), first["coords"].tolist())
            with self.assertRaisesRegex(ValueError, "micro-batch 1"):
                ObservationTextureCacheDataset.collate_fn(
                    [dataset[0], dataset[1]]
                )

    def test_rejects_directory_without_samples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "no observation texture"):
                ObservationTextureCacheDataset(directory)


if __name__ == "__main__":
    unittest.main()
import json
