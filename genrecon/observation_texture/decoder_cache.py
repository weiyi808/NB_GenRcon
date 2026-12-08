"""Validated decoder inputs and observation-pyramid cache records."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from genrecon.observation_texture.cache import sha256_file


STAGES = ("256", "128", "64")
SCHEMA_VERSION = 1
_PARENT_KEYS = ("64_to_128", "128_to_256")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PART_NAME_RE = re.compile(r"^chunk_[0-9]{3}$")
_MAX_CACHE_FILE_BYTES = 64 * 1024**3
_METADATA_KEYS = {
    "schema_version",
    "part_name",
    "decoder_input_file",
    "decoder_input_sha256",
    "observation_pyramid_file",
    "observation_pyramid_sha256",
    "source_digests",
}


def _require_tensor(name: str, value: Any) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if value.device.type != "cpu":
        raise ValueError(f"{name} must be stored on CPU")
    return value


def _validate_coords(name: str, coords: torch.Tensor) -> int:
    _require_tensor(name, coords)
    if coords.ndim != 2 or tuple(coords.shape[1:]) != (4,):
        raise ValueError(f"{name} must have shape (P, 4)")
    if coords.dtype != torch.int32:
        raise ValueError(f"{name} must use torch.int32")
    if not bool(torch.all(coords[:, 0] == 0)):
        raise ValueError(f"{name} batch coordinates must all be zero")
    point_count = int(coords.shape[0])
    if point_count == 0:
        raise ValueError(f"{name} must contain at least one point")
    if int(torch.unique(coords, dim=0).shape[0]) != point_count:
        raise ValueError(f"{name} coordinates must be unique")
    return point_count


def _validate_float_tensor(name: str, value: torch.Tensor) -> None:
    if not torch.is_floating_point(value):
        raise ValueError(f"{name} must use a floating-point dtype")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")


def _validate_unit_interval(name: str, value: torch.Tensor) -> None:
    _validate_float_tensor(name, value)
    if bool(torch.any((value < 0.0) | (value > 1.0))):
        raise ValueError(f"{name} must stay in [0, 1]")


@dataclass
class SparseRecord:
    coords: torch.Tensor
    feats: torch.Tensor

    def validate(self) -> "SparseRecord":
        point_count = _validate_coords("coords", self.coords)
        _require_tensor("feats", self.feats)
        if self.feats.ndim != 2 or int(self.feats.shape[0]) != point_count:
            raise ValueError("feats must have shape (P, C)")
        _validate_float_tensor("feats", self.feats)
        return self


def _validate_stage_coords(stage_coords: Any) -> dict[str, torch.Tensor]:
    if not isinstance(stage_coords, dict) or set(stage_coords) != set(STAGES):
        raise ValueError(f"stage_coords must have exact stage keys {STAGES}")
    for stage in STAGES:
        _validate_coords(f"stage_coords[{stage!r}]", stage_coords[stage])
    return stage_coords


def _validate_sha(name: str, value: Any) -> None:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")


def _validate_part_name(part_name: Any) -> str:
    if type(part_name) is not str or _PART_NAME_RE.fullmatch(part_name) is None:
        raise ValueError("part_name must match chunk_[0-9]{3}")
    return part_name


def _resolved_root(root: str | os.PathLike[str]) -> Path:
    return Path(root).resolve()


def _bundle_path(root: Path, part_name: str, suffix: str) -> Path:
    part_name = _validate_part_name(part_name)
    resolved_root = root.resolve()
    path = resolved_root / f"{part_name}.{suffix}"
    if path.parent != resolved_root:
        raise ValueError("bundle artifact must be a direct child of the resolved root")
    return path


def _reject_symlink(path: Path, name: str) -> None:
    if path.is_symlink():
        raise ValueError(f"{name} must not be a symlink")


def _validate_source_digests(source_digests: Any) -> dict[str, str]:
    if not isinstance(source_digests, dict):
        raise ValueError("source_digests must be a dictionary")
    for key, value in source_digests.items():
        if not isinstance(key, str) or not key:
            raise ValueError("source_digests keys must be non-empty strings")
        if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
            raise ValueError("source_digests values must be lowercase SHA-256 hex digests")
    return source_digests


def _validate_extra(extra: Any) -> dict[str, Any]:
    if extra is None:
        return {}
    if not isinstance(extra, dict):
        raise ValueError("extra must be a dictionary")
    active_containers: set[int] = set()
    for key, value in extra.items():
        if type(key) is not str:
            raise ValueError("extra keys must be strings")
        _validate_json_value(value, f"extra[{key!r}]", active_containers)
    try:
        json.dumps(extra, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("extra must be strict JSON serializable") from exc
    return extra


def _validate_json_value(value: Any, path: str, active_containers: set[int]) -> None:
    if value is None or type(value) is bool or type(value) is int or type(value) is str:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"extra contains a non-finite JSON number at {path}")
        return
    if type(value) in (list, dict):
        container_id = id(value)
        if container_id in active_containers:
            raise ValueError(f"cyclic metadata value at {path}")
        active_containers.add(container_id)
        try:
            if type(value) is list:
                for index, item in enumerate(value):
                    _validate_json_value(item, f"{path}[{index}]", active_containers)
            else:
                for key, item in value.items():
                    if type(key) is not str:
                        raise ValueError(f"extra nested JSON keys must be strings at {path}")
                    _validate_json_value(item, f"{path}[{key!r}]", active_containers)
        finally:
            active_containers.remove(container_id)
        return
    raise ValueError(f"extra contains an unsupported JSON value at {path}")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


@dataclass
class DecoderInputCache:
    latent: SparseRecord
    guide_subs: tuple[SparseRecord, SparseRecord, SparseRecord, SparseRecord]
    stage_coords: dict[str, torch.Tensor]
    original_output: SparseRecord
    owned_output_mask: torch.Tensor
    decoder_config_sha256: str
    decoder_checkpoint_sha256: str

    def validate(self) -> "DecoderInputCache":
        self.latent.validate()
        if not isinstance(self.guide_subs, tuple) or len(self.guide_subs) != 4:
            raise ValueError("guide_subs must contain exactly four SparseRecords")
        for index, guide in enumerate(self.guide_subs):
            if not isinstance(guide, SparseRecord):
                raise ValueError(f"guide_subs[{index}] must be a SparseRecord")
            guide.validate()

        _validate_stage_coords(self.stage_coords)
        output_points = self.original_output.validate().coords.shape[0]
        if tuple(self.original_output.feats.shape) != (int(output_points), 6):
            raise ValueError("original_output.feats must have shape (P, 6) with 6 channels")
        _validate_unit_interval("original_output.feats", self.original_output.feats)
        if not torch.equal(self.original_output.coords, self.stage_coords["64"]):
            raise ValueError("original_output.coords must equal stage_coords['64']")

        _require_tensor("owned_output_mask", self.owned_output_mask)
        if self.owned_output_mask.dtype != torch.bool or self.owned_output_mask.ndim != 1:
            raise ValueError("owned_output_mask must be bool with shape (P,)")
        if int(self.owned_output_mask.shape[0]) != int(output_points):
            raise ValueError("owned_output_mask must have one value per output row")
        if not bool(self.owned_output_mask.any()):
            raise ValueError("owned_output_mask must contain an owned output point")

        _validate_sha("decoder_config_sha256", self.decoder_config_sha256)
        _validate_sha("decoder_checkpoint_sha256", self.decoder_checkpoint_sha256)
        return self


@dataclass
class DecoderObservationRecord:
    coords: torch.Tensor
    generated_rgb: torch.Tensor
    observed_rgb: torch.Tensor
    reliability: torch.Tensor
    observation_mask: torch.Tensor
    target_rgb: torch.Tensor
    target_mask: torch.Tensor
    edges: torch.Tensor
    camera_ids: torch.Tensor

    def validate(self) -> "DecoderObservationRecord":
        point_count = _validate_coords("coords", self.coords)
        tensors = {
            "generated_rgb": self.generated_rgb,
            "observed_rgb": self.observed_rgb,
            "reliability": self.reliability,
            "observation_mask": self.observation_mask,
            "target_rgb": self.target_rgb,
            "target_mask": self.target_mask,
            "edges": self.edges,
            "camera_ids": self.camera_ids,
        }
        for name, value in tensors.items():
            _require_tensor(name, value)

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
                raise ValueError(f"{name} must have dtype {dtype} and shape {shape}")

        if self.edges.dtype != torch.int64 or self.edges.ndim != 2 or self.edges.shape[1] != 2:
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
            _validate_unit_interval(name, tensors[name])
        if not bool(self.observation_mask.any()):
            raise ValueError("observation_mask must contain an observed point")
        invalid_reliability = self.reliability[~self.observation_mask]
        if invalid_reliability.numel() and bool(torch.any(invalid_reliability != 0)):
            raise ValueError("reliability must be zero outside observation_mask")
        if not bool(self.target_mask.any()):
            raise ValueError("target_mask must contain a supervised point")
        return self


@dataclass
class ObservationPyramidCache:
    final: DecoderObservationRecord
    stage_coords: dict[str, torch.Tensor]
    parent_indices: dict[str, torch.Tensor]

    def validate(self) -> "ObservationPyramidCache":
        self.final.validate()
        _validate_stage_coords(self.stage_coords)
        if not torch.equal(self.final.coords, self.stage_coords["64"]):
            raise ValueError("final.coords must equal stage_coords['64'] row-for-row")
        if not isinstance(self.parent_indices, dict) or set(self.parent_indices) != set(_PARENT_KEYS):
            raise ValueError(f"parent_indices must have exact keys {_PARENT_KEYS}")
        stage_sizes = {stage: int(self.stage_coords[stage].shape[0]) for stage in STAGES}
        expected = {
            "64_to_128": (stage_sizes["64"], stage_sizes["128"]),
            "128_to_256": (stage_sizes["128"], stage_sizes["256"]),
        }
        for name, (child_count, parent_count) in expected.items():
            values = _require_tensor(f"parent_indices[{name!r}]", self.parent_indices[name])
            if values.dtype != torch.int64 or values.ndim != 1 or int(values.shape[0]) != child_count:
                raise ValueError(
                    f"parent_indices[{name!r}] must be int64 with one value per child row"
                )
            if values.numel() and (int(values.min()) < 0 or int(values.max()) >= parent_count):
                raise ValueError(f"parent_indices[{name!r}] contain invalid parent indices")
        return self


def _sparse_payload(record: SparseRecord) -> dict[str, torch.Tensor]:
    record.validate()
    return {
        "coords": record.coords.detach().contiguous().cpu(),
        "feats": record.feats.detach().contiguous().cpu(),
    }


def _observation_payload(record: DecoderObservationRecord) -> dict[str, torch.Tensor]:
    record.validate()
    return {
        name: getattr(record, name).detach().contiguous().cpu()
        for name in (
            "coords",
            "generated_rgb",
            "observed_rgb",
            "reliability",
            "observation_mask",
            "target_rgb",
            "target_mask",
            "edges",
            "camera_ids",
        )
    }


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    _reject_symlink(path, "cache destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_decoder_input(path: str | os.PathLike[str], cache: DecoderInputCache) -> None:
    cache.validate()
    payload = {
        "latent": _sparse_payload(cache.latent),
        "guide_subs": [_sparse_payload(guide) for guide in cache.guide_subs],
        "stage_coords": {
            stage: cache.stage_coords[stage].detach().contiguous().cpu() for stage in STAGES
        },
        "original_output": _sparse_payload(cache.original_output),
        "owned_output_mask": cache.owned_output_mask.detach().contiguous().cpu(),
        "decoder_config_sha256": cache.decoder_config_sha256,
        "decoder_checkpoint_sha256": cache.decoder_checkpoint_sha256,
    }
    _atomic_torch_save(Path(path), payload)


def _require_mapping_payload(payload: Any, keys: set[str], name: str) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != keys:
        raise ValueError(f"cache payload fields do not match {name}")
    return payload


def _sparse_from_payload(payload: Any, name: str) -> SparseRecord:
    fields = _require_mapping_payload(payload, {"coords", "feats"}, name)
    return SparseRecord(coords=fields["coords"], feats=fields["feats"])


def _file_identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_mode),
        int(value.st_size),
        int(value.st_mtime_ns),
    )


def _hash_stream(stream: Any) -> str:
    digest = hashlib.sha256()
    stream.seek(0)
    while chunk := stream.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def _load_torch_payload_stable(
    source: Path,
    *,
    expected_digest: str | None,
    label: str,
) -> Any:
    """Hash and load one artifact through the same open file descriptor.

    The second hash and path identity check catch both in-place writes and an
    atomic replacement occurring while ``torch.load`` is running, without
    retaining a second full serialized byte buffer in memory.
    """
    _reject_symlink(source, label)
    try:
        path_before = os.lstat(source)
        if not stat.S_ISREG(path_before.st_mode):
            raise ValueError(f"{label} must be a regular file: {source.name}")
        if path_before.st_size <= 0 or path_before.st_size > _MAX_CACHE_FILE_BYTES:
            raise ValueError(f"{label} has an unreasonable file size: {source.name}")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(source, flags)
    except OSError as exc:
        raise ValueError(f"{label} cannot be opened: {source.name}") from exc

    try:
        try:
            stream = os.fdopen(descriptor, "rb", closefd=True)
        except BaseException:
            os.close(descriptor)
            raise
        with stream:
            fd_before = os.fstat(stream.fileno())
            if _file_identity(fd_before) != _file_identity(path_before):
                raise ValueError(f"{label} was replaced before loading: {source.name}")
            digest_before = _hash_stream(stream)
            if expected_digest is not None and digest_before != expected_digest:
                raise ValueError(f"cache file digest mismatch: {source.name}")
            stream.seek(0)
            payload = torch.load(stream, map_location="cpu", weights_only=True)
            digest_after = _hash_stream(stream)
            fd_after = os.fstat(stream.fileno())
            path_after = os.lstat(source)
            if (
                digest_after != digest_before
                or _file_identity(fd_after) != _file_identity(fd_before)
                or _file_identity(path_after) != _file_identity(path_before)
            ):
                raise ValueError(f"{label} changed or was replaced during loading: {source.name}")
            if expected_digest is not None and digest_after != expected_digest:
                raise ValueError(f"cache file digest mismatch: {source.name}")
            return payload
    except ValueError:
        raise
    except (OSError, RuntimeError, EOFError) as exc:
        raise ValueError(f"{label} could not be loaded: {source.name}") from exc


def _decoder_input_from_payload(payload: Any) -> DecoderInputCache:
    fields = _require_mapping_payload(
        payload,
        {
            "latent",
            "guide_subs",
            "stage_coords",
            "original_output",
            "owned_output_mask",
            "decoder_config_sha256",
            "decoder_checkpoint_sha256",
        },
        "DecoderInputCache",
    )
    if not isinstance(fields["guide_subs"], (list, tuple)) or len(fields["guide_subs"]) != 4:
        raise ValueError("guide_subs must contain exactly four records")
    cache = DecoderInputCache(
        latent=_sparse_from_payload(fields["latent"], "latent"),
        guide_subs=tuple(
            _sparse_from_payload(guide, f"guide_subs[{index}]")
            for index, guide in enumerate(fields["guide_subs"])
        ),
        stage_coords=fields["stage_coords"],
        original_output=_sparse_from_payload(fields["original_output"], "original_output"),
        owned_output_mask=fields["owned_output_mask"],
        decoder_config_sha256=fields["decoder_config_sha256"],
        decoder_checkpoint_sha256=fields["decoder_checkpoint_sha256"],
    )
    return cache.validate()


def load_decoder_input(path: str | os.PathLike[str]) -> DecoderInputCache:
    source = Path(path)
    payload = _load_torch_payload_stable(
        source, expected_digest=None, label="decoder input artifact"
    )
    return _decoder_input_from_payload(payload)


def save_observation_pyramid(
    path: str | os.PathLike[str], cache: ObservationPyramidCache
) -> None:
    cache.validate()
    payload = {
        "final": _observation_payload(cache.final),
        "stage_coords": {
            stage: cache.stage_coords[stage].detach().contiguous().cpu() for stage in STAGES
        },
        "parent_indices": {
            name: cache.parent_indices[name].detach().contiguous().cpu()
            for name in _PARENT_KEYS
        },
    }
    _atomic_torch_save(Path(path), payload)


def load_observation_pyramid(
    path: str | os.PathLike[str],
) -> ObservationPyramidCache:
    source = Path(path)
    payload = _load_torch_payload_stable(
        source, expected_digest=None, label="observation pyramid artifact"
    )
    fields = _require_mapping_payload(
        payload, {"final", "stage_coords", "parent_indices"}, "ObservationPyramidCache"
    )
    final_fields = _require_mapping_payload(
        fields["final"],
        {
            "coords",
            "generated_rgb",
            "observed_rgb",
            "reliability",
            "observation_mask",
            "target_rgb",
            "target_mask",
            "edges",
            "camera_ids",
        },
        "DecoderObservationRecord",
    )
    cache = ObservationPyramidCache(
        final=DecoderObservationRecord(**final_fields),
        stage_coords=fields["stage_coords"],
        parent_indices=fields["parent_indices"],
    )
    return cache.validate()


def _metadata_path(root: str | os.PathLike[str], part_name: str) -> Path:
    return _bundle_path(_resolved_root(root), part_name, "metadata.json")


def _atomic_write_text(path: Path, text: str) -> None:
    _reject_symlink(path, "metadata destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_bundle_metadata(
    root: str | os.PathLike[str],
    part_name: str,
    *,
    source_digests: dict[str, str],
    extra: dict[str, Any] | None = None,
) -> None:
    part_name = _validate_part_name(part_name)
    source_digests = _validate_source_digests(source_digests)
    extra = _validate_extra(extra)
    root_path = _resolved_root(root)
    decoder_file = f"{part_name}.decoder_input.pt"
    pyramid_file = f"{part_name}.observation_pyramid.pt"
    decoder_path = _bundle_path(root_path, part_name, "decoder_input.pt")
    pyramid_path = _bundle_path(root_path, part_name, "observation_pyramid.pt")
    _reject_symlink(decoder_path, "decoder input artifact")
    _reject_symlink(pyramid_path, "observation pyramid artifact")
    metadata_path = _metadata_path(root_path, part_name)
    _reject_symlink(metadata_path, "metadata destination")
    required = {
        "schema_version": SCHEMA_VERSION,
        "part_name": part_name,
        "decoder_input_file": decoder_file,
        "decoder_input_sha256": sha256_file(decoder_path),
        "observation_pyramid_file": pyramid_file,
        "observation_pyramid_sha256": sha256_file(pyramid_path),
        "source_digests": source_digests,
    }
    metadata = dict(extra)
    metadata.update(required)
    try:
        serialized = (
            json.dumps(metadata, allow_nan=False, ensure_ascii=True, indent=2, sort_keys=True)
            + "\n"
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("metadata must be strict JSON serializable") from exc
    _atomic_write_text(metadata_path, serialized)


def _load_and_verify_metadata(root: Path, part_name: str) -> dict[str, Any]:
    part_name = _validate_part_name(part_name)
    root = _resolved_root(root)
    path = _metadata_path(root, part_name)
    _reject_symlink(path, "metadata artifact")
    if not path.is_file():
        raise ValueError(f"metadata file is missing: {path.name}")
    try:
        metadata = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, ValueError) as exc:
        raise ValueError("metadata is not valid JSON") from exc
    if not isinstance(metadata, dict) or not _METADATA_KEYS.issubset(metadata):
        raise ValueError("metadata is missing required fields")
    if type(metadata["schema_version"]) is not int or metadata["schema_version"] != SCHEMA_VERSION:
        raise ValueError("metadata schema version mismatch")
    if type(metadata["part_name"]) is not str or metadata["part_name"] != part_name:
        raise ValueError("metadata part_name mismatch")
    expected_files = {
        "decoder_input_file": f"{part_name}.decoder_input.pt",
        "observation_pyramid_file": f"{part_name}.observation_pyramid.pt",
    }
    for key, expected in expected_files.items():
        if type(metadata[key]) is not str or metadata[key] != expected:
            raise ValueError(f"metadata {key} mismatch")
    _validate_source_digests(metadata["source_digests"])

    _validate_sha("decoder_input_sha256", metadata["decoder_input_sha256"])
    _validate_sha("observation_pyramid_sha256", metadata["observation_pyramid_sha256"])
    for digest_key, filename in (
        ("decoder_input_sha256", expected_files["decoder_input_file"]),
        ("observation_pyramid_sha256", expected_files["observation_pyramid_file"]),
    ):
        artifact_path = _bundle_path(root, part_name, filename.removeprefix(f"{part_name}."))
        _reject_symlink(artifact_path, f"{digest_key} artifact")
        if not artifact_path.is_file():
            raise ValueError(f"cache file is missing for digest verification: {filename}")
    return metadata


def load_decoder_observation_bundle(
    root: str | os.PathLike[str], part_name: str
) -> tuple[DecoderInputCache, ObservationPyramidCache, dict[str, Any]]:
    root_path = _resolved_root(root)
    metadata = _load_and_verify_metadata(root_path, part_name)
    decoder_input_path = _bundle_path(root_path, part_name, "decoder_input.pt")
    pyramid_path = _bundle_path(root_path, part_name, "observation_pyramid.pt")
    decoder_input = _decoder_input_from_payload(
        _load_torch_payload_stable(
            decoder_input_path,
            expected_digest=metadata["decoder_input_sha256"],
            label="decoder input artifact",
        )
    )
    pyramid_payload = _load_torch_payload_stable(
        pyramid_path,
        expected_digest=metadata["observation_pyramid_sha256"],
        label="observation pyramid artifact",
    )
    fields = _require_mapping_payload(
        pyramid_payload, {"final", "stage_coords", "parent_indices"}, "ObservationPyramidCache"
    )
    final_fields = _require_mapping_payload(
        fields["final"],
        {
            "coords",
            "generated_rgb",
            "observed_rgb",
            "reliability",
            "observation_mask",
            "target_rgb",
            "target_mask",
            "edges",
            "camera_ids",
        },
        "DecoderObservationRecord",
    )
    observation_pyramid = ObservationPyramidCache(
        final=DecoderObservationRecord(**final_fields),
        stage_coords=fields["stage_coords"],
        parent_indices=fields["parent_indices"],
    ).validate()
    return decoder_input, observation_pyramid, metadata
