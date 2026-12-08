"""Dataset for verified, complete decoder observation cache bundles."""

from __future__ import annotations

import copy
import json
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ..modules import sparse as sp
from ..observation_texture.decoder_cache import (
    SCHEMA_VERSION,
    STAGES,
    DecoderInputCache,
    ObservationPyramidCache,
    SparseRecord,
    load_decoder_observation_bundle,
)
from ..observation_texture.cache import sha256_file


_METADATA_SUFFIX = ".metadata.json"
_PART_NAME_RE = re.compile(r"^chunk_[0-9]{3}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BASE_METADATA_KEYS = {
    "schema_version",
    "part_name",
    "decoder_input_file",
    "decoder_input_sha256",
    "observation_pyramid_file",
    "observation_pyramid_sha256",
    "source_digests",
}
def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _resolve_root(value: str | os.PathLike[str]) -> Path:
    raw = os.fspath(value)
    if "\x00" in raw or "://" in raw:
        raise ValueError("dataset root must be a local path")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    current = path
    while True:
        if current.is_symlink():
            raise ValueError("dataset root path must not contain a symlink")
        if current.parent == current:
            break
        current = current.parent
    if not path.exists():
        raise FileNotFoundError(f"decoder observation cache path not found: {path}")
    if not path.is_dir():
        raise ValueError(f"decoder observation cache root must be a directory: {path}")
    return path.resolve()


def _validate_part_names(part_names: Sequence[str] | None) -> tuple[str, ...] | None:
    if part_names is None:
        return None
    if isinstance(part_names, (str, bytes, bytearray)) or not isinstance(
        part_names, Sequence
    ):
        raise TypeError("part_names must be a non-empty sequence of strings")
    if not part_names:
        raise ValueError("part_names must be a non-empty sequence")

    names = tuple(part_names)
    for part_name in names:
        if type(part_name) is not str:
            raise TypeError("part_names entries must be strings")
        if _PART_NAME_RE.fullmatch(part_name) is None:
            raise ValueError(
                f"part_names entries must be canonical chunk_NNN names: {part_name!r}"
            )
    if len(set(names)) != len(names):
        raise ValueError("part_names entries must be unique")
    return names


def _regular_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symlink: {path.name}")
    if not path.exists() or not path.is_file():
        raise ValueError(f"{label} must be a regular file: {path.name}")


def _safe_basename(value: Any, field: str) -> str:
    if type(value) is not str or not value:
        raise ValueError(f"metadata {field} must be a relative basename")
    if "\x00" in value or "\\" in value:
        raise ValueError(f"metadata {field} must be a relative basename")
    path = Path(value)
    if path.is_absolute() or path.name != value or path.parts != (value,):
        raise ValueError(f"metadata {field} must be a relative basename")
    if value in {".", ".."}:
        raise ValueError(f"metadata {field} must be a relative basename")
    return value


def _validate_sha(value: Any, field: str) -> None:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"metadata {field} must be a lowercase SHA-256 digest")


def _file_identity(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_mode),
        int(value.st_size),
        int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


def _stable_file_digest(
    path: Path, label: str
) -> tuple[str, tuple[int, int, int, int, int, int]]:
    _regular_file(path, label)
    try:
        path_before = os.lstat(path)
        descriptor = os.open(
            path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        )
    except OSError as exc:
        raise ValueError(f"{label} cannot be opened: {path}") from exc
    try:
        try:
            stream = os.fdopen(descriptor, "rb", closefd=True)
        except BaseException:
            os.close(descriptor)
            raise
        with stream:
            fd_before = os.fstat(stream.fileno())
            if _file_identity(fd_before) != _file_identity(path_before):
                raise ValueError(f"{label} was replaced while opening: {path}")
        digest = sha256_file(path)
        path_after = os.lstat(path)
        if _file_identity(path_after) != _file_identity(path_before):
            raise ValueError(f"{label} changed or was replaced while hashing: {path}")
        return digest, _file_identity(fd_before)
    except OSError as exc:
        raise ValueError(f"{label} could not be hashed: {path}") from exc


def _external_path(value: Any, field: str) -> Path:
    if type(value) is not str or "\x00" in value or "://" in value:
        raise ValueError(f"metadata {field} must be an absolute local path")
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"metadata {field} must be an absolute local path")
    current = path
    while True:
        if current.is_symlink():
            raise ValueError(f"metadata {field} path must not contain a symlink")
        if current.parent == current:
            break
        current = current.parent
    return path


@dataclass(frozen=True)
class _ExternalFingerprint:
    field: str
    metadata_path: str
    resolved_path: str
    digest: str
    identity: tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class _BundleManifest:
    metadata_path: Path
    part_name: str
    metadata_digest: str
    metadata: dict[str, Any]
    metadata_json: str
    external: tuple[_ExternalFingerprint, ...]


def _read_metadata(path: Path) -> dict[str, Any]:
    _regular_file(path, "metadata artifact")
    try:
        metadata = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"metadata is not valid JSON: {path.name}") from exc
    if not isinstance(metadata, dict) or not _BASE_METADATA_KEYS.issubset(metadata):
        raise ValueError(f"metadata is missing required fields: {path.name}")
    if type(metadata["schema_version"]) is not int or metadata["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"metadata schema version mismatch: {path.name}")

    sample_stem = path.name[: -len(_METADATA_SUFFIX)]
    if not _PART_NAME_RE.fullmatch(sample_stem):
        raise ValueError(f"metadata filename does not contain a valid sample stem: {path.name}")
    if metadata["part_name"] != sample_stem:
        raise ValueError(f"metadata part_name mismatch: {path.name}")
    for field, expected in (
        ("decoder_input_file", f"{sample_stem}.decoder_input.pt"),
        ("observation_pyramid_file", f"{sample_stem}.observation_pyramid.pt"),
    ):
        actual = _safe_basename(metadata[field], field)
        if actual != expected:
            raise ValueError(f"metadata {field} mismatch: {path.name}")
    _validate_sha(metadata["decoder_input_sha256"], "decoder_input_sha256")
    _validate_sha(metadata["observation_pyramid_sha256"], "observation_pyramid_sha256")
    if not isinstance(metadata["source_digests"], dict):
        raise ValueError(f"metadata source_digests must be a dictionary: {path.name}")
    for source_name, source_digest in metadata["source_digests"].items():
        if type(source_name) is not str or not source_name:
            raise ValueError(f"metadata source_digests keys must be non-empty strings: {path.name}")
        _validate_sha(source_digest, f"source_digests[{source_name!r}]")

    for path_field, digest_field in (
        ("decoder_checkpoint_path", "decoder_checkpoint_sha256"),
        ("decoder_config_path", "decoder_config_sha256"),
    ):
        checkpoint_path = metadata.get(path_field)
        if type(checkpoint_path) is not str or not Path(checkpoint_path).is_absolute():
            raise ValueError(f"metadata {path_field} must be an absolute path")
        _validate_sha(metadata.get(digest_field), digest_field)
    return metadata


def _read_metadata_manifest(path: Path) -> tuple[dict[str, Any], str]:
    digest_before, _ = _stable_file_digest(path, "metadata artifact")
    metadata = _read_metadata(path)
    digest_after, _ = _stable_file_digest(path, "metadata artifact")
    if digest_before != digest_after:
        raise ValueError(f"metadata changed while being read: {path.name}")
    return metadata, digest_before


def _normalize_metadata(metadata: dict[str, Any]) -> tuple[dict[str, Any], str]:
    normalized = json.loads(
        json.dumps(
            copy.deepcopy(metadata),
            allow_nan=False,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return normalized, json.dumps(
        normalized, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )


def _external_manifest(metadata: dict[str, Any]) -> tuple[_ExternalFingerprint, ...]:
    entries: list[_ExternalFingerprint] = []
    for path_field, digest_field in (
        ("decoder_checkpoint_path", "decoder_checkpoint_sha256"),
        ("decoder_config_path", "decoder_config_sha256"),
    ):
        path = _external_path(metadata[path_field], path_field)
        expected = metadata[digest_field]
        actual, identity = _stable_file_digest(path, path_field)
        if actual != expected:
            raise ValueError(f"{path_field} digest does not match metadata")
        entries.append(
            _ExternalFingerprint(
                field=path_field,
                metadata_path=str(path),
                resolved_path=str(path.resolve()),
                digest=expected,
                identity=identity,
            )
        )
    return tuple(entries)


def _current_identity(path: Path, label: str) -> tuple[int, int, int, int, int, int]:
    _regular_file(path, label)
    try:
        value = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"{label} cannot be stat-ed: {path}") from exc
    if not stat.S_ISREG(value.st_mode):
        raise ValueError(f"{label} must be a regular file: {path}")
    return _file_identity(value)


def _verify_external_identity(entry: _ExternalFingerprint) -> None:
    path = _external_path(entry.metadata_path, entry.field)
    resolved_path = str(path.resolve())
    if resolved_path != entry.resolved_path:
        raise ValueError(f"{entry.field} path changed")
    if _current_identity(path, entry.field) != entry.identity:
        raise ValueError(f"{entry.field} identity changed")


def _verify_manifest(manifest: _BundleManifest) -> None:
    actual_metadata, _ = _stable_file_digest(manifest.metadata_path, "metadata artifact")
    if actual_metadata != manifest.metadata_digest:
        raise ValueError(f"metadata manifest changed: {manifest.metadata_path.name}")
    for entry in manifest.external:
        _verify_external_identity(entry)


def _clone_tensor(value: torch.Tensor) -> torch.Tensor:
    return value.detach().contiguous().clone()


def _sparse_tensor(record: SparseRecord) -> sp.SparseTensor:
    return sp.SparseTensor(
        feats=_clone_tensor(record.feats),
        coords=_clone_tensor(record.coords),
    )


def _sparse_input(cache: DecoderInputCache) -> tuple[sp.SparseTensor, tuple[sp.SparseTensor, ...], sp.SparseTensor]:
    return (
        _sparse_tensor(cache.latent),
        tuple(_sparse_tensor(guide) for guide in cache.guide_subs),
        _sparse_tensor(cache.original_output),
    )


def _validate_cross_cache_topology(
    decoder_input: DecoderInputCache, pyramid: ObservationPyramidCache
) -> None:
    if not torch.equal(decoder_input.original_output.coords, pyramid.final.coords):
        raise ValueError("decoder input and observation pyramid final coordinates do not align")
    for stage in STAGES:
        if not torch.equal(decoder_input.stage_coords[stage], pyramid.stage_coords[stage]):
            raise ValueError(
                f"decoder input and observation pyramid stage coordinates do not align: {stage}"
            )
    if decoder_input.owned_output_mask.shape != pyramid.final.target_mask.shape:
        raise ValueError("owned_output_mask does not align with observation pyramid rows")


class ObservationTextureDecoderCacheDataset(Dataset):
    """Load one complete verified decoder scene per sample.

    Sparse topology is intentionally never sampled or truncated. Cache files are
    loaded afresh for every item so callers cannot mutate a shared tensor.
    """

    def __init__(
        self,
        roots: str | os.PathLike[str],
        *,
        part_names: Sequence[str] | None = None,
    ) -> None:
        requested_parts = _validate_part_names(part_names)
        root = _resolve_root(roots)
        if requested_parts is None:
            metadata_paths = tuple(
                sorted(
                    (path for path in root.glob(f"*{_METADATA_SUFFIX}")),
                    key=lambda path: path.name,
                )
            )
        else:
            metadata_paths = tuple(
                root / f"{part_name}{_METADATA_SUFFIX}"
                for part_name in requested_parts
            )
            missing_parts = [
                part_name
                for part_name, metadata_path in zip(requested_parts, metadata_paths)
                if not metadata_path.exists()
            ]
            if missing_parts:
                raise ValueError(
                    "requested decoder observation bundle metadata is missing: "
                    + ", ".join(missing_parts)
                )
        if not metadata_paths:
            raise ValueError(f"no decoder observation bundle metadata found in {root}")

        records: list[_BundleManifest] = []
        for metadata_path in metadata_paths:
            metadata, metadata_digest = _read_metadata_manifest(metadata_path)
            normalized_metadata, metadata_json = _normalize_metadata(metadata)
            part_name = metadata["part_name"]
            decoder_path = root / metadata["decoder_input_file"]
            pyramid_path = root / metadata["observation_pyramid_file"]
            _regular_file(decoder_path, "decoder input artifact")
            _regular_file(pyramid_path, "observation pyramid artifact")
            records.append(
                _BundleManifest(
                    metadata_path=metadata_path,
                    part_name=part_name,
                    metadata_digest=metadata_digest,
                    metadata=copy.deepcopy(normalized_metadata),
                    metadata_json=metadata_json,
                    external=_external_manifest(metadata),
                )
            )
        self.root = root
        self._manifest = tuple(records)
        self.metadata_paths = tuple(entry.metadata_path for entry in self._manifest)
        self.paths = self.metadata_paths
        self._part_names = tuple(entry.part_name for entry in self._manifest)

    def __len__(self) -> int:
        return len(self.metadata_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        manifest = self._manifest[index]
        _verify_manifest(manifest)
        decoder_input, pyramid, metadata = load_decoder_observation_bundle(
            self.root, manifest.part_name
        )
        _verify_manifest(manifest)
        _, metadata_json = _normalize_metadata(metadata)
        if metadata_json != manifest.metadata_json:
            raise ValueError("metadata manifest contents changed during loading")
        for entry in manifest.external:
            if (
                metadata.get(entry.field) != entry.metadata_path
                or metadata.get(entry.field.replace("_path", "_sha256")) != entry.digest
            ):
                raise ValueError(f"metadata {entry.field} fingerprint changed during loading")
        if decoder_input.decoder_checkpoint_sha256 != metadata["decoder_checkpoint_sha256"]:
            raise ValueError("decoder checkpoint fingerprint does not match metadata")
        if decoder_input.decoder_config_sha256 != metadata["decoder_config_sha256"]:
            raise ValueError("decoder config fingerprint does not match metadata")
        _validate_cross_cache_topology(decoder_input, pyramid)
        latent, guide_subs, original_output = _sparse_input(decoder_input)
        final = pyramid.final
        return {
            "sample_id": manifest.part_name,
            "latent": latent,
            "guide_subs": guide_subs,
            "original_output": original_output,
            "owned_output_mask": _clone_tensor(decoder_input.owned_output_mask),
            "stage_coords": {
                stage: _clone_tensor(pyramid.stage_coords[stage]) for stage in STAGES
            },
            "parent_indices": {
                name: _clone_tensor(pyramid.parent_indices[name])
                for name in ("64_to_128", "128_to_256")
            },
            "generated_rgb": _clone_tensor(final.generated_rgb),
            "observed_rgb": _clone_tensor(final.observed_rgb),
            "reliability": _clone_tensor(final.reliability),
            "observation_mask": _clone_tensor(final.observation_mask),
            "target_rgb": _clone_tensor(final.target_rgb),
            "target_mask": _clone_tensor(final.target_mask),
            "edges": _clone_tensor(final.edges),
            "camera_ids": _clone_tensor(final.camera_ids),
            "metadata": copy.deepcopy(metadata),
            "decoder_checkpoint_path": metadata["decoder_checkpoint_path"],
            "decoder_checkpoint_sha256": metadata["decoder_checkpoint_sha256"],
            "decoder_config_path": metadata["decoder_config_path"],
            "decoder_config_sha256": metadata["decoder_config_sha256"],
            "topology_token": (
                f"{metadata['decoder_input_sha256']}"
                f":{metadata['observation_pyramid_sha256']}"
            ),
        }

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        if len(batch) != 1:
            raise ValueError("ObservationTextureDecoderCacheDataset requires micro-batch 1")
        return batch[0]


__all__ = ["ObservationTextureDecoderCacheDataset"]
