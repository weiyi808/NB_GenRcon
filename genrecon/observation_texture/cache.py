"""Validated on-disk samples for observation-guided texture training."""

from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass, fields
from pathlib import Path

import torch


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ObservationTextureSample:
    coords: torch.Tensor
    generated_rgb: torch.Tensor
    observed_rgb: torch.Tensor
    reliability: torch.Tensor
    observation_mask: torch.Tensor
    target_rgb: torch.Tensor
    target_mask: torch.Tensor
    edges: torch.Tensor
    camera_ids: torch.Tensor

    def validate(self) -> "ObservationTextureSample":
        tensors = {field.name: getattr(self, field.name) for field in fields(self)}
        for name, value in tensors.items():
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{name} must be a torch.Tensor")
            if value.device.type != "cpu":
                raise ValueError(f"{name} must be stored on CPU")

        if self.coords.ndim != 2 or self.coords.shape[1] != 3:
            raise ValueError("coords must have shape (P, 3)")
        if self.coords.dtype != torch.int32:
            raise ValueError("coords must use torch.int32")
        point_count = int(self.coords.shape[0])
        if point_count == 0:
            raise ValueError("coords must contain at least one point")

        if self.observed_rgb.ndim != 3 or self.observed_rgb.shape[2] != 3:
            raise ValueError("observed_rgb must have shape (P, V, 3)")
        view_count = int(self.observed_rgb.shape[1])
        if view_count == 0:
            raise ValueError("observed_rgb must contain at least one view")

        expected = {
            "generated_rgb": (torch.float32, (point_count, 3)),
            "observed_rgb": (torch.float32, (point_count, view_count, 3)),
            "reliability": (torch.float32, (point_count, view_count, 4)),
            "observation_mask": (torch.bool, (point_count, view_count)),
            "target_rgb": (torch.float32, (point_count, 3)),
            "target_mask": (torch.bool, (point_count,)),
            "camera_ids": (torch.int32, (view_count,)),
        }
        for name, (dtype, shape) in expected.items():
            value = tensors[name]
            if value.dtype != dtype or tuple(value.shape) != shape:
                raise ValueError(
                    f"{name} must have dtype {dtype} and shape {shape}"
                )

        if self.edges.dtype != torch.int64 or (
            self.edges.ndim != 2 or self.edges.shape[1] != 2
        ):
            raise ValueError("edges must be int64 with shape (E, 2)")
        if self.edges.numel():
            if int(self.edges.min()) < 0 or int(self.edges.max()) >= point_count:
                raise ValueError("edges contain point indices outside coords")
            if not bool(torch.all(self.edges[:, 0] < self.edges[:, 1])):
                raise ValueError("edges must be ordered with source < target")
            edge_rows = [tuple(edge) for edge in self.edges.tolist()]
            if edge_rows != sorted(set(edge_rows)):
                raise ValueError("edges must be unique and lexicographically sorted")

        for name in ("generated_rgb", "observed_rgb", "reliability", "target_rgb"):
            value = tensors[name]
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must contain only finite values")
            if bool(torch.any((value < 0.0) | (value > 1.0))):
                raise ValueError(f"{name} must stay in [0, 1]")

        if not bool(self.observation_mask.any()):
            raise ValueError("observation_mask must contain an observed point")
        invalid_reliability = self.reliability[~self.observation_mask]
        if invalid_reliability.numel() and bool(torch.any(invalid_reliability != 0)):
            raise ValueError("reliability must be zero outside observation_mask")
        if not bool(torch.equal(self.coords.unique(dim=0), self.coords)):
            raise ValueError("coords must be unique and lexicographically sorted")
        if not bool(self.target_mask.any()):
            raise ValueError("target_mask must contain a supervised point")
        return self


def build_six_neighbor_edges(coords: torch.Tensor) -> torch.Tensor:
    """Return undirected positive-axis edges for integer voxel coordinates."""
    if not isinstance(coords, torch.Tensor) or coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords must be a tensor with shape (P, 3)")
    if coords.dtype not in (torch.int16, torch.int32, torch.int64):
        raise ValueError("coords must use an integer dtype")
    rows = [tuple(int(value) for value in row) for row in coords.cpu().tolist()]
    if len(rows) != len(set(rows)):
        raise ValueError("coords must be unique")
    lookup = {coordinate: index for index, coordinate in enumerate(rows)}
    edges: list[tuple[int, int]] = []
    for source, (x, y, z) in enumerate(rows):
        for neighbor in ((x + 1, y, z), (x, y + 1, z), (x, y, z + 1)):
            target = lookup.get(neighbor)
            if target is not None:
                edges.append((min(source, target), max(source, target)))
    if not edges:
        return torch.empty((0, 2), dtype=torch.int64)
    return torch.tensor(sorted(set(edges)), dtype=torch.int64)


def _tensor_payload(sample: ObservationTextureSample) -> dict[str, torch.Tensor]:
    sample.validate()
    return {
        field.name: getattr(sample, field.name).detach().contiguous().cpu()
        for field in fields(sample)
    }


def save_observation_texture_sample(
    path: str | os.PathLike[str], sample: ObservationTextureSample
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        torch.save(_tensor_payload(sample), temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_observation_texture_sample(
    path: str | os.PathLike[str],
) -> ObservationTextureSample:
    source = Path(path)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    expected_keys = {field.name for field in fields(ObservationTextureSample)}
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise ValueError("cache payload fields do not match ObservationTextureSample")
    sample = ObservationTextureSample(**payload)
    sample.validate()
    return sample
