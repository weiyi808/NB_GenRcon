"""Assemble captured decoder inputs and registered observations into a pyramid cache."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any, Iterable

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genrecon.observation_texture.cache import (  # noqa: E402
    ObservationTextureSample,
    load_observation_texture_sample,
    sha256_file,
)
from genrecon.observation_texture.decoder_cache import (  # noqa: E402
    DecoderInputCache,
    DecoderObservationRecord,
    ObservationPyramidCache,
    load_decoder_input,
    save_observation_pyramid,
)
from genrecon.observation_texture.pyramid import build_observation_pyramid  # noqa: E402


DEFAULT_DECODER_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "scvae"
    / "tex_vae_next_dc_f16c32_fp16_ft_512.json"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a verified multi-scale observation pyramid for the texture decoder."
    )
    parser.add_argument("--decoder-input", required=True, help="captured decoder input .pt")
    parser.add_argument("--observation-cache", required=True, help="registered observation .pt")
    parser.add_argument("--output-dir", required=True, help="cache bundle output directory")
    parser.add_argument("--part-name", required=True, help="part name such as chunk_007")
    parser.add_argument("--scene-dir", required=True, help="scene source directory")
    parser.add_argument("--tex-checkpoint", required=True, help="local texture decoder checkpoint")
    parser.add_argument(
        "--decoder-config",
        default=str(DEFAULT_DECODER_CONFIG),
        help="local decoder config JSON (default: %(default)s)",
    )
    return parser


def _regular_file(value: str | os.PathLike[str], label: str) -> Path:
    raw = os.fspath(value)
    if "://" in raw:
        raise ValueError(f"{label} must be a local path")
    path = Path(raw).expanduser()
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink")
    path = path.resolve()
    if not path.exists() or not path.is_file():
        raise ValueError(f"{label} must be a regular file: {path}")
    return path


def _scene_dir(value: str | os.PathLike[str]) -> Path:
    raw = os.fspath(value)
    if "://" in raw:
        raise ValueError("scene_dir must be a local path")
    path = Path(raw).expanduser()
    if path.is_symlink():
        raise ValueError("scene_dir must not be a symlink")
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(f"scene_dir must be a directory: {path}")
    return path


def _scene_sources(scene_dir: Path) -> tuple[Path, ...]:
    sources: list[Path] = []
    for path in sorted(scene_dir.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"scene source must not be a symlink: {path}")
        if path.is_file():
            sources.append(path.resolve())
    return tuple(sources)


def _source_paths(arguments: argparse.Namespace) -> tuple[Path, ...]:
    decoder_input = _regular_file(arguments.decoder_input, "decoder input")
    observation_cache = _regular_file(arguments.observation_cache, "observation cache")
    tex_checkpoint = _regular_file(arguments.tex_checkpoint, "texture checkpoint")
    decoder_config = _regular_file(arguments.decoder_config, "decoder config")
    scene_dir = _scene_dir(arguments.scene_dir)
    paths = [decoder_input, observation_cache, tex_checkpoint, decoder_config]
    paths.extend(_scene_sources(scene_dir))
    unique: dict[str, Path] = {str(path): path for path in paths}
    return tuple(unique[key] for key in sorted(unique))


def _hash_sources(paths: Iterable[Path]) -> dict[str, str]:
    return {str(path.resolve()): sha256_file(path) for path in sorted(paths, key=str)}


def _snapshot_sources(arguments: argparse.Namespace) -> dict[str, str]:
    return _hash_sources(_source_paths(arguments))


def _verify_sources(arguments: argparse.Namespace, expected: dict[str, str]) -> None:
    try:
        actual_paths = _source_paths(arguments)
    except (OSError, ValueError) as exc:
        raise RuntimeError("source set changed during cache construction") from exc
    expected_paths = set(expected)
    actual_path_set = {str(path.resolve()) for path in actual_paths}
    if actual_path_set != expected_paths:
        raise RuntimeError(
            "source set changed during cache construction: "
            f"added={sorted(actual_path_set - expected_paths)}, "
            f"removed={sorted(expected_paths - actual_path_set)}"
        )
    actual = _hash_sources(actual_paths)
    if actual != expected:
        changed = sorted(set(actual) | set(expected))
        changed = [path for path in changed if actual.get(path) != expected.get(path)]
        raise RuntimeError(f"source changed during cache construction: {changed}")


def _canonical_args(arguments: argparse.Namespace) -> dict[str, Any]:
    values = vars(arguments).copy()
    for key in ("decoder_input", "observation_cache", "output_dir", "scene_dir", "tex_checkpoint", "decoder_config"):
        values[key] = str(Path(values[key]).expanduser().resolve())
    return {key: values[key] for key in sorted(values)}


def _lexicographic_order(rows: torch.Tensor) -> torch.Tensor:
    order = torch.arange(rows.shape[0], device=rows.device, dtype=torch.int64)
    for column in range(rows.shape[1] - 1, -1, -1):
        order = order[torch.argsort(rows[order, column], stable=True)]
    return order


def _source_row_map(
    decoder_coords: torch.Tensor, observation_coords: torch.Tensor
) -> torch.Tensor:
    if decoder_coords.ndim != 2 or tuple(decoder_coords.shape[1:]) != (4,):
        raise ValueError("decoder output coordinates must have shape (P, 4)")
    if decoder_coords.dtype != torch.int32:
        raise ValueError("decoder output coordinates must use torch.int32")
    if not bool(torch.all(decoder_coords[:, 0] == 0)):
        raise ValueError("decoder output batch coordinates must be zero")
    if observation_coords.ndim != 2 or tuple(observation_coords.shape[1:]) != (3,):
        raise ValueError("observation coordinates must have shape (P, 3)")
    if observation_coords.dtype != torch.int32:
        raise ValueError("observation coordinates must use torch.int32")
    if decoder_coords.device != observation_coords.device:
        raise ValueError("decoder and observation coordinates must share a device")

    decoder_xyz = decoder_coords[:, 1:].to(dtype=torch.int64)
    observation_xyz = observation_coords.to(dtype=torch.int64)
    decoder_count = int(decoder_xyz.shape[0])
    observation_count = int(observation_xyz.shape[0])
    combined = torch.cat((decoder_xyz, observation_xyz), dim=0)
    origin = torch.arange(combined.shape[0], device=combined.device, dtype=torch.int64)
    is_decoder = origin < decoder_count
    order = _lexicographic_order(combined)
    sorted_rows = combined[order]
    sorted_origin = origin[order]
    sorted_is_decoder = is_decoder[order]

    group_start = torch.ones(sorted_rows.shape[0], dtype=torch.bool, device=combined.device)
    if sorted_rows.shape[0] > 1:
        group_start[1:] = torch.any(sorted_rows[1:] != sorted_rows[:-1], dim=1)
    group_ids = torch.cumsum(group_start.to(torch.int64), dim=0) - 1
    group_count = int(group_start.sum())
    decoder_counts = torch.zeros(group_count, dtype=torch.int64, device=combined.device)
    observation_counts = torch.zeros(group_count, dtype=torch.int64, device=combined.device)
    decoder_positions = torch.nonzero(sorted_is_decoder, as_tuple=False).flatten()
    observation_positions = torch.nonzero(~sorted_is_decoder, as_tuple=False).flatten()
    decoder_counts.index_add_(0, group_ids[decoder_positions], torch.ones_like(decoder_positions))
    observation_counts.index_add_(0, group_ids[observation_positions], torch.ones_like(observation_positions))
    if bool(torch.any(decoder_counts > 1)):
        raise ValueError("decoder output contains duplicate coordinate")
    if bool(torch.any(observation_counts > 1)):
        raise ValueError("duplicate observation coordinate")

    decoder_by_group = torch.full(
        (group_count,), -1, dtype=torch.int64, device=combined.device
    )
    decoder_by_group.index_copy_(
        0, group_ids[decoder_positions], sorted_origin[decoder_positions]
    )
    matched_decoder_rows = decoder_by_group[group_ids[observation_positions]]
    if bool(torch.any(matched_decoder_rows < 0)):
        raise ValueError("observation coordinate is outside decoder output")
    source_to_decoder = torch.empty(
        observation_count, dtype=torch.int64, device=combined.device
    )
    source_rows = sorted_origin[observation_positions] - decoder_count
    source_to_decoder[source_rows] = matched_decoder_rows
    return source_to_decoder


def _remap_edges(edges: torch.Tensor, source_to_decoder: torch.Tensor, point_count: int) -> torch.Tensor:
    if edges.ndim != 2 or tuple(edges.shape[1:]) != (2,) or edges.dtype != torch.int64:
        raise ValueError("observation edges must be int64 with shape (E, 2)")
    if edges.numel() == 0:
        return torch.empty((0, 2), dtype=torch.int64)
    if int(edges.min()) < 0 or int(edges.max()) >= point_count:
        raise ValueError("observation edges contain invalid source rows")
    remapped = source_to_decoder[edges]
    remapped = torch.sort(remapped, dim=1).values
    remapped = torch.unique(remapped, dim=0)
    order = torch.argsort(remapped[:, 1], stable=True)
    order = order[torch.argsort(remapped[order, 0], stable=True)]
    return remapped[order].contiguous()


def build_bundle(
    decoder_input: DecoderInputCache,
    observation_sample: ObservationTextureSample,
) -> ObservationPyramidCache:
    """Align a P3 observation sample to the captured decoder's exact P4 rows."""
    if not isinstance(decoder_input, DecoderInputCache):
        raise TypeError("decoder_input must be a DecoderInputCache")
    if not isinstance(observation_sample, ObservationTextureSample):
        raise TypeError("observation_sample must be an ObservationTextureSample")
    decoder_input.validate()
    source_to_decoder = _source_row_map(
        decoder_input.original_output.coords, observation_sample.coords
    )
    observation_sample.validate()
    point_count = int(decoder_input.original_output.coords.shape[0])
    view_count = int(observation_sample.observed_rgb.shape[1])
    observed_rgb = torch.zeros((point_count, view_count, 3), dtype=torch.float32)
    reliability = torch.zeros((point_count, view_count, 4), dtype=torch.float32)
    observation_mask = torch.zeros((point_count, view_count), dtype=torch.bool)
    target_rgb = torch.zeros((point_count, 3), dtype=torch.float32)
    target_mask = torch.zeros(point_count, dtype=torch.bool)
    observed_rgb[source_to_decoder] = observation_sample.observed_rgb
    reliability[source_to_decoder] = observation_sample.reliability
    observation_mask[source_to_decoder] = observation_sample.observation_mask
    target_rgb[source_to_decoder] = observation_sample.target_rgb
    target_mask[source_to_decoder] = observation_sample.target_mask
    final = DecoderObservationRecord(
        coords=decoder_input.original_output.coords.detach().contiguous().cpu(),
        generated_rgb=decoder_input.original_output.feats[:, :3].detach().contiguous().cpu(),
        observed_rgb=observed_rgb,
        reliability=reliability,
        observation_mask=observation_mask,
        target_rgb=target_rgb,
        target_mask=target_mask,
        edges=_remap_edges(
            observation_sample.edges,
            source_to_decoder,
            int(observation_sample.coords.shape[0]),
        ),
        camera_ids=observation_sample.camera_ids.detach().contiguous().cpu(),
    )
    return build_observation_pyramid(final, decoder_input.stage_coords)


def assemble_observation_pyramid_cache(
    decoder_input: DecoderInputCache,
    observation_sample: ObservationTextureSample,
) -> ObservationPyramidCache:
    return build_bundle(decoder_input, observation_sample)


def _json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _output_dir(value: str | os.PathLike[str]) -> Path:
    raw = os.fspath(value)
    if "://" in raw:
        raise ValueError("output_dir must be a local path")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    current = path
    while True:
        if current.is_symlink():
            raise ValueError("output_dir path must not contain a symlink")
        if current.parent == current:
            break
        current = current.parent
    return path.resolve()


def _destination_paths(output_dir: Path, part_name: str) -> tuple[Path, Path, Path]:
    if not isinstance(part_name, str) or re.fullmatch(r"chunk_[0-9]{3}", part_name) is None:
        raise ValueError("part_name must match chunk_[0-9]{3}")
    if output_dir.exists() and output_dir.is_symlink():
        raise ValueError("output_dir must not be a symlink")
    output_dir.mkdir(parents=True, exist_ok=True)
    pyramid = output_dir / f"{part_name}.observation_pyramid.pt"
    metadata = output_dir / f"{part_name}.metadata.json"
    decoder_input = output_dir / f"{part_name}.decoder_input.pt"
    for path, label in (
        (decoder_input, "decoder input destination"),
        (pyramid, "observation pyramid destination"),
        (metadata, "metadata destination"),
    ):
        if path.is_symlink():
            raise ValueError(f"{label} must not be a symlink")
        if path.exists() and not path.is_file():
            raise ValueError(f"{label} must be a regular file")
    return decoder_input, pyramid, metadata


def _publish_pair(
    staged_decoder_input: Path | None,
    staged_pyramid: Path,
    staged_metadata: Path,
    decoder_input_path: Path,
    pyramid_path: Path,
    metadata_path: Path,
) -> None:
    backups: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        destinations = [pyramid_path, metadata_path]
        if staged_decoder_input is not None:
            destinations.insert(0, decoder_input_path)
        for destination in destinations:
            if destination.exists():
                backup = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.bak")
                os.replace(destination, backup)
                backups.append((destination, backup))
        if staged_decoder_input is not None:
            os.replace(staged_decoder_input, decoder_input_path)
            published.append(decoder_input_path)
        os.replace(staged_pyramid, pyramid_path)
        published.append(pyramid_path)
        os.replace(staged_metadata, metadata_path)
        published.append(metadata_path)
    except BaseException:
        for destination in published:
            destination.unlink(missing_ok=True)
        for destination, backup in reversed(backups):
            if backup.exists():
                os.replace(backup, destination)
        raise
    finally:
        staged_pyramid.unlink(missing_ok=True)
        staged_metadata.unlink(missing_ok=True)
        if staged_decoder_input is not None:
            staged_decoder_input.unlink(missing_ok=True)
        for _, backup in backups:
            backup.unlink(missing_ok=True)


def build_cache(arguments: argparse.Namespace) -> Path:
    output_dir = _output_dir(arguments.output_dir)
    scene_dir = _scene_dir(arguments.scene_dir)
    if output_dir == scene_dir or output_dir.is_relative_to(scene_dir):
        raise ValueError("output_dir must not be inside scene_dir")
    decoder_output_path, pyramid_path, metadata_path = _destination_paths(output_dir, arguments.part_name)
    source_paths = _source_paths(arguments)
    source_set = set(source_paths)
    for destination in (pyramid_path, metadata_path):
        if destination in source_set:
            raise ValueError(f"output path collides with a source file: {destination}")
    input_candidate = Path(arguments.decoder_input).expanduser().resolve()
    if decoder_output_path in source_set and decoder_output_path != input_candidate:
        raise ValueError(f"decoder input destination collides with a source file: {decoder_output_path}")
    source_digests = _snapshot_sources(arguments)
    decoder_input_path = _regular_file(arguments.decoder_input, "decoder input")
    observation_path = _regular_file(arguments.observation_cache, "observation cache")
    decoder_input = load_decoder_input(decoder_input_path)
    observation_sample = load_observation_texture_sample(observation_path)
    pyramid = build_bundle(decoder_input, observation_sample)
    _verify_sources(arguments, source_digests)

    decoder_input_digest = sha256_file(decoder_input_path)
    if decoder_output_path == decoder_input_path:
        staged_decoder_input = None
    elif decoder_output_path.exists():
        if not decoder_output_path.is_file():
            raise ValueError(f"decoder input destination must be a regular file: {decoder_output_path}")
        if sha256_file(decoder_output_path) != decoder_input_digest:
            raise ValueError("decoder input destination collides with a different cache")
        staged_decoder_input = None
    else:
        staged_decoder_input = decoder_output_path.with_name(
            f".{decoder_output_path.name}.{uuid.uuid4().hex}.tmp"
        )

    staged_pyramid = pyramid_path.with_name(f".{pyramid_path.name}.{uuid.uuid4().hex}.tmp")
    staged_metadata = metadata_path.with_name(f".{metadata_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        if staged_decoder_input is not None:
            shutil.copyfile(decoder_input_path, staged_decoder_input)
        save_observation_pyramid(staged_pyramid, pyramid)
        _verify_sources(arguments, source_digests)
        decoder_checkpoint = _regular_file(arguments.tex_checkpoint, "texture checkpoint")
        decoder_config = _regular_file(arguments.decoder_config, "decoder config")
        metadata = {
            "schema_version": 1,
            "part_name": arguments.part_name,
            "decoder_input_file": f"{arguments.part_name}.decoder_input.pt",
            "decoder_input_sha256": decoder_input_digest,
            "observation_pyramid_file": f"{arguments.part_name}.observation_pyramid.pt",
            "observation_pyramid_sha256": sha256_file(staged_pyramid),
            "source_digests": source_digests,
            "decoder_checkpoint_path": str(decoder_checkpoint),
            "decoder_checkpoint_sha256": sha256_file(decoder_checkpoint),
            "decoder_config_path": str(decoder_config),
            "decoder_config_sha256": sha256_file(decoder_config),
            "camera_ids": [int(value) for value in pyramid.final.camera_ids.tolist()],
            "stage_counts": {stage: int(pyramid.stage_coords[stage].shape[0]) for stage in ("256", "128", "64")},
            "ownership_counts": {
                "owned_output": int(decoder_input.owned_output_mask.sum()),
                "context_output": int((~decoder_input.owned_output_mask).sum()),
                "observed_output": int(pyramid.final.observation_mask.any(dim=1).sum()),
                "target_output": int(pyramid.final.target_mask.sum()),
            },
            "canonical_args": _canonical_args(arguments),
        }
        _json_write(staged_metadata, metadata)
        _verify_sources(arguments, source_digests)
        _publish_pair(
            staged_decoder_input,
            staged_pyramid,
            staged_metadata,
            decoder_output_path,
            pyramid_path,
            metadata_path,
        )
    except BaseException:
        if staged_decoder_input is not None:
            staged_decoder_input.unlink(missing_ok=True)
        staged_pyramid.unlink(missing_ok=True)
        staged_metadata.unlink(missing_ok=True)
        raise
    return pyramid_path


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    path = build_cache(arguments)
    print(f"observation pyramid cache written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
