"""Dataset for validated observation-texture point caches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ..observation_texture.cache import (
    ObservationTextureSample,
    load_observation_texture_sample,
    sha256_file,
)


class ObservationTextureCacheDataset(Dataset):
    def __init__(
        self,
        roots: str,
        *,
        max_points: int | None = None,
        seed: int = 42,
        require_metadata: bool = False,
    ) -> None:
        root = Path(roots).expanduser().resolve()
        if root.is_file():
            if root.suffix != ".pt":
                raise ValueError(f"observation texture cache must be a .pt file: {root}")
            self.paths = (root,)
        elif root.is_dir():
            self.paths = tuple(sorted(root.glob("*.pt")))
        else:
            raise FileNotFoundError(f"observation texture cache path not found: {root}")
        if not self.paths:
            raise ValueError(f"no observation texture cache samples found in {root}")
        if not isinstance(require_metadata, bool):
            raise ValueError("require_metadata must be bool")
        if require_metadata:
            for path in self.paths:
                metadata_path = path.with_suffix(".metadata.json")
                if not metadata_path.is_file():
                    raise ValueError(f"cache metadata not found: {metadata_path}")
                try:
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid cache metadata: {metadata_path}") from exc
                expected = metadata.get("cache_digest") if isinstance(metadata, dict) else None
                if expected != sha256_file(path):
                    raise ValueError(f"cache digest does not match metadata: {path}")
        if max_points is not None and (
            isinstance(max_points, bool) or int(max_points) <= 0
        ):
            raise ValueError("max_points must be a positive integer or None")
        if isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        self.max_points = None if max_points is None else int(max_points)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def _selected_indices(
        self, sample: ObservationTextureSample, index: int
    ) -> torch.Tensor:
        point_count = sample.coords.shape[0]
        if self.max_points is None or point_count <= self.max_points:
            return torch.arange(point_count, dtype=torch.int64)

        support = sample.observation_mask.any(dim=1)
        categories = (
            support & sample.target_mask,
            support & ~sample.target_mask,
            ~support & sample.target_mask,
            ~support & ~sample.target_mask,
        )
        generator = torch.Generator().manual_seed(self.seed + index)
        selected: list[torch.Tensor] = []
        remaining = self.max_points
        for category in categories:
            candidates = torch.nonzero(category, as_tuple=False).flatten()
            if candidates.numel() == 0 or remaining == 0:
                continue
            order = torch.randperm(candidates.numel(), generator=generator)
            chosen = candidates[order[:remaining]]
            selected.append(chosen)
            remaining -= int(chosen.numel())
        if not selected:
            raise RuntimeError("point subsampling selected no cache points")
        return torch.sort(torch.cat(selected)).values

    @staticmethod
    def _subsample(
        sample: ObservationTextureSample, selected: torch.Tensor
    ) -> ObservationTextureSample:
        point_count = sample.coords.shape[0]
        old_to_new = torch.full((point_count,), -1, dtype=torch.int64)
        old_to_new[selected] = torch.arange(selected.numel(), dtype=torch.int64)
        if sample.edges.numel():
            remapped = old_to_new[sample.edges]
            keep_edges = (remapped >= 0).all(dim=1)
            edges = remapped[keep_edges]
        else:
            edges = torch.empty((0, 2), dtype=torch.int64)
        reduced = ObservationTextureSample(
            coords=sample.coords[selected].contiguous(),
            generated_rgb=sample.generated_rgb[selected].contiguous(),
            observed_rgb=sample.observed_rgb[selected].contiguous(),
            reliability=sample.reliability[selected].contiguous(),
            observation_mask=sample.observation_mask[selected].contiguous(),
            target_rgb=sample.target_rgb[selected].contiguous(),
            target_mask=sample.target_mask[selected].contiguous(),
            edges=edges.contiguous(),
            camera_ids=sample.camera_ids,
        )
        reduced.validate()
        return reduced

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = load_observation_texture_sample(self.paths[index])
        selected = self._selected_indices(sample, index)
        sample = self._subsample(sample, selected)
        result = {
            "sample_id": self.paths[index].stem,
            "coords": sample.coords,
            "generated_rgb": sample.generated_rgb,
            "observed_rgb": sample.observed_rgb,
            "reliability": sample.reliability,
            "observation_mask": sample.observation_mask,
            "target_rgb": sample.target_rgb,
            "target_mask": sample.target_mask,
            "edges": sample.edges,
            "camera_ids": sample.camera_ids,
        }
        return result

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        if len(batch) != 1:
            raise ValueError("ObservationTextureCacheDataset requires micro-batch 1")
        return batch[0]
