"""Fingerprinting and persistence for projection scoring results."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import BinaryIO, Callable, Iterable, Mapping

import numpy as np

from .types import ProjectionCache, _projection_cache_from_owned, thaw_json


SCHEMA_NAME = "genrecon.projection_cache"
SCHEMA_VERSION = 1
NPZ_NAME = "projection_cache.npz"
METADATA_NAME = "projection_cache.json"
# Bounds admit large production scenes while preventing unbounded parser allocations.
MAX_METADATA_BYTES = 1024 * 1024
MAX_FACE_COUNT = 50_000_000
MAX_TOP_K = 64
MAX_CACHE_UNCOMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
MAX_CACHE_COMPRESSED_BYTES = 2 * 1024 * 1024 * 1024
HASH_CHUNK_SIZE = 1024 * 1024
ARRAY_DTYPES = {
    "best_camera": np.dtype(np.int32),
    "best_score": np.dtype(np.float32),
    "top_camera_ids": np.dtype(np.int32),
    "top_weights": np.dtype(np.float32),
}
METADATA_KEYS = {
    "schema", "version", "generation_uuid", "generation_file", "npz_sha256",
    "input_fingerprint", "parameters", "parameters_canonical",
    "face_count", "top_k", "arrays",
}
DESCRIPTOR_KEYS = {"dtype", "shape"}
GENERATION_RE = re.compile(
    r"projection_cache\.([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
    r"[0-9a-f]{4}-[0-9a-f]{12})\.npz"
)


class _AtomicWriteError(OSError):
    def __init__(self, cause: Exception, *, replaced: bool) -> None:
        super().__init__(str(cause))
        self.replaced = replaced


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            thaw_json(value), sort_keys=True, separators=(",", ":"),
            ensure_ascii=True, allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("parameters must be JSON-compatible") from exc


def _hash_file(
    path: Path,
    chunk_size: int,
    file_opener: Callable[[Path, str], BinaryIO],
) -> bytes:
    digest = hashlib.sha256()
    with file_opener(path, "rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.digest()


def _update_framed_digest(digest: object, label: str, value: bytes) -> None:
    encoded_label = label.encode("ascii")
    digest.update(struct.pack(">H", len(encoded_label)))
    digest.update(encoded_label)
    digest.update(struct.pack(">I", len(value)))
    digest.update(value)


def build_input_fingerprint(
    glb_path: Path | str,
    camera_json_path: Path | str,
    transform_json_path: Path | str,
    image_paths: Iterable[Path | str],
    parameters: Mapping[str, object],
    *,
    chunk_size: int = 1024 * 1024,
    file_opener: Callable[[Path, str], BinaryIO] = open,
) -> str:
    """Build a deterministic SHA-256 fingerprint without reading images."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    for label, path in (
        ("glb", Path(glb_path)),
        ("camera_json", Path(camera_json_path)),
        ("transform_json", Path(transform_json_path)),
    ):
        _update_framed_digest(
            digest, label, _hash_file(path, chunk_size, file_opener)
        )

    image_records = []
    for raw_path in image_paths:
        path = Path(raw_path).resolve(strict=True)
        stat = path.stat()
        normalized = os.path.normcase(str(path))
        image_records.append([normalized, stat.st_size, stat.st_mtime_ns])
    _update_framed_digest(
        digest, "images", _canonical_json(image_records).encode("utf-8")
    )
    _update_framed_digest(
        digest, "parameters", _canonical_json(parameters).encode("utf-8")
    )
    return digest.hexdigest()


compute_input_fingerprint = build_input_fingerprint


def _atomic_write(path: Path, writer: Callable[[object], None], binary: bool) -> None:
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent
    )
    temp_path = Path(temp_name)
    mode = "wb" if binary else "w"
    kwargs = {} if binary else {"encoding": "utf-8", "newline": "\n"}
    replaced = False
    try:
        with _fdopen_owned(fd, mode, **kwargs) as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
        replaced = True
        _fsync_directory(path.parent)
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        raise _AtomicWriteError(exc, replaced=replaced) from exc
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _fdopen_owned(fd: int, mode: str, **kwargs: object) -> BinaryIO:
    try:
        return os.fdopen(fd, mode, **kwargs)
    except BaseException:
        os.close(fd)
        raise


def _fsync_directory(path: Path) -> None:
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_fd = os.open(path, directory_flags)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _hash_stream(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    stream.seek(0)
    while True:
        chunk = stream.read(HASH_CHUNK_SIZE)
        if not chunk:
            break
        digest.update(chunk)
    stream.seek(0)
    return digest.hexdigest()


def _serialize_metadata(metadata: dict) -> bytes:
    encoded = json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if len(encoded) > MAX_METADATA_BYTES:
        raise ValueError("projection cache metadata is too large")
    return encoded


def _write_npz_temp(output_path: Path, arrays: dict[str, np.ndarray]) -> Path:
    fd, temp_name = tempfile.mkstemp(
        prefix=".projection_cache.", suffix=".npz.tmp", dir=output_path
    )
    temp_path = Path(temp_name)
    try:
        with _fdopen_owned(fd, "wb") as stream:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        return temp_path
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        temp_path.unlink(missing_ok=True)
        raise


def _update_alias(output_path: Path, generation_path: Path) -> None:
    alias_path = output_path / NPZ_NAME
    fd, temp_name = tempfile.mkstemp(
        prefix=".projection_cache.alias.", suffix=".tmp", dir=output_path
    )
    temp_alias = Path(temp_name)
    try:
        with generation_path.open("rb") as source, _fdopen_owned(fd, "wb") as target:
            while True:
                chunk = source.read(HASH_CHUNK_SIZE)
                if not chunk:
                    break
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temp_alias, alias_path)
        _fsync_directory(output_path)
    finally:
        temp_alias.unlink(missing_ok=True)


def save_projection_cache(cache: ProjectionCache, output_dir: Path | str) -> None:
    output_path = Path(output_dir)
    arrays = {name: getattr(cache, name) for name in ARRAY_DTYPES}
    face_count = int(cache.best_camera.shape[0])
    top_k = int(cache.top_camera_ids.shape[1])
    if face_count > MAX_FACE_COUNT:
        raise ValueError("projection cache face_count exceeds configured limit")
    if top_k > MAX_TOP_K:
        raise ValueError("projection cache top_k exceeds configured limit")
    if sum(array.nbytes for array in arrays.values()) > MAX_CACHE_UNCOMPRESSED_BYTES:
        raise ValueError("projection cache array bytes exceed configured limit")
    output_path.mkdir(parents=True, exist_ok=True)
    generation_uuid = str(uuid.uuid4())
    generation_file = f"projection_cache.{generation_uuid}.npz"
    generation_path = output_path / generation_file
    temp_path = _write_npz_temp(output_path, arrays)
    generation_committed = False
    try:
        with temp_path.open("rb") as stream:
            npz_sha256 = _hash_stream(stream)
            metadata = {
                "schema": SCHEMA_NAME,
                "version": SCHEMA_VERSION,
                "generation_uuid": generation_uuid,
                "generation_file": generation_file,
                "npz_sha256": npz_sha256,
                "input_fingerprint": cache.input_fingerprint,
                "parameters": thaw_json(cache.parameters),
                "parameters_canonical": _canonical_json(cache.parameters),
                "face_count": face_count,
                "top_k": top_k,
                "arrays": {
                    name: {"dtype": str(array.dtype), "shape": list(array.shape)}
                    for name, array in arrays.items()
                },
            }
            encoded_metadata = _serialize_metadata(metadata)
            _validate_npz_stream(stream, metadata)
        os.replace(temp_path, generation_path)
        _fsync_directory(output_path)
        generation_committed = True
        try:
            # Manifest replacement is the sole commit point for a generation.
            _atomic_write(
                output_path / METADATA_NAME,
                lambda stream: stream.write(encoded_metadata),
                binary=True,
            )
        except BaseException as exc:
            if not getattr(exc, "replaced", False):
                generation_path.unlink(missing_ok=True)
                _fsync_directory(output_path)
                generation_committed = False
            raise
    finally:
        temp_path.unlink(missing_ok=True)
        if not generation_committed:
            generation_path.unlink(missing_ok=True)

    try:
        _update_alias(output_path, generation_path)
    except OSError:
        # This compatibility snapshot costs one copy; canonical loading is unaffected.
        pass


def _load_metadata(path: Path) -> dict:
    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate metadata key: {key}")
            result[key] = value
        return result

    try:
        with path.open("rb") as stream:
            encoded = stream.read(MAX_METADATA_BYTES + 1)
        if len(encoded) > MAX_METADATA_BYTES:
            raise ValueError("projection cache metadata is too large")
        metadata = json.loads(
            encoded.decode("utf-8"), object_pairs_hook=unique_object
        )
    except ValueError as exc:
        if "too large" in str(exc):
            raise
        raise ValueError(f"invalid projection cache metadata: {exc}") from exc
    except (FileNotFoundError, OSError) as exc:
        raise ValueError(f"invalid projection cache metadata: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("invalid projection cache metadata: expected JSON object")
    if set(metadata) != METADATA_KEYS:
        raise ValueError("invalid projection cache metadata keys")
    if metadata["schema"] != SCHEMA_NAME:
        raise ValueError("invalid projection cache schema")
    if type(metadata["version"]) is not int or metadata["version"] != SCHEMA_VERSION:
        raise ValueError("invalid projection cache version")
    try:
        generation = uuid.UUID(metadata["generation_uuid"])
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("invalid projection cache generation_uuid") from exc
    if str(generation) != metadata["generation_uuid"]:
        raise ValueError("invalid projection cache generation_uuid")
    generation_file = metadata["generation_file"]
    if not isinstance(generation_file, str):
        raise ValueError("invalid projection cache generation_file")
    match = GENERATION_RE.fullmatch(generation_file)
    if match is None or match.group(1) != metadata["generation_uuid"]:
        raise ValueError("invalid projection cache generation_file")
    for field in ("npz_sha256", "input_fingerprint"):
        value = metadata[field]
        if (
            not isinstance(value, str) or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError(f"invalid projection cache {field} metadata")
    if not isinstance(metadata["parameters"], dict):
        raise ValueError("invalid projection cache parameters metadata")
    if not isinstance(metadata["parameters_canonical"], str):
        raise ValueError("invalid projection cache canonical parameter metadata")
    face_count = metadata["face_count"]
    top_k = metadata["top_k"]
    if type(face_count) is not int or not 0 <= face_count <= MAX_FACE_COUNT:
        raise ValueError("invalid projection cache face_count")
    if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError("invalid projection cache top_k")
    arrays = metadata["arrays"]
    if not isinstance(arrays, dict) or set(arrays) != set(ARRAY_DTYPES):
        raise ValueError("invalid projection cache array metadata keys")
    expected_shapes = {
        "best_camera": [face_count],
        "best_score": [face_count],
        "top_camera_ids": [face_count, top_k],
        "top_weights": [face_count, top_k],
    }
    for name, dtype in ARRAY_DTYPES.items():
        descriptor = arrays[name]
        if not isinstance(descriptor, dict) or set(descriptor) != DESCRIPTOR_KEYS:
            raise ValueError(f"invalid projection cache {name} descriptor keys")
        if descriptor["dtype"] != str(dtype):
            raise ValueError(f"invalid projection cache {name} descriptor dtype")
        shape = descriptor["shape"]
        if (
            not isinstance(shape, list)
            or any(type(dimension) is not int for dimension in shape)
            or shape != expected_shapes[name]
        ):
            raise ValueError(f"invalid projection cache {name} descriptor shape")
    return metadata


def _validate_npy_member(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    name: str,
    metadata: dict,
) -> None:
    try:
        with archive.open(info, "r") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(
                    stream, max_header_size=10_000
                )
            elif version in ((2, 0), (3, 0)):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(
                    stream, max_header_size=10_000
                )
            else:
                raise ValueError(f"unsupported NPY version {version}")
            header_bytes = stream.tell()
    except (EOFError, OSError, ValueError, zipfile.BadZipFile) as exc:
        raise ValueError(f"invalid projection cache NPY header for {name}: {exc}") from exc
    if dtype.hasobject:
        raise ValueError(f"invalid projection cache {name} object dtype")
    expected_dtype = ARRAY_DTYPES[name]
    if (
        dtype.kind != expected_dtype.kind
        or dtype.itemsize != expected_dtype.itemsize
        or dtype.byteorder not in ("<", "=")
    ):
        raise ValueError(f"invalid projection cache {name} dtype")
    if fortran_order:
        raise ValueError(f"invalid projection cache {name}: arrays must be C-order")
    expected_shape = tuple(metadata["arrays"][name]["shape"])
    if shape != expected_shape:
        raise ValueError(f"invalid projection cache {name} shape")
    element_count = 1
    for dimension in shape:
        element_count *= dimension
    expected_payload = element_count * expected_dtype.itemsize
    if info.file_size - header_bytes != expected_payload:
        raise ValueError(f"invalid projection cache {name} payload byte count")


def _validate_npz_stream(stream: BinaryIO, metadata: dict) -> None:
    file_stat = os.fstat(stream.fileno())
    if not stat.S_ISREG(file_stat.st_mode):
        raise ValueError("invalid projection cache generation is not a regular file")
    if file_stat.st_size > MAX_CACHE_COMPRESSED_BYTES:
        raise ValueError("invalid projection cache archive file size exceeds limit")
    if _hash_stream(stream) != metadata["npz_sha256"]:
        raise ValueError("invalid projection cache NPZ hash")
    expected_members = {f"{name}.npy" for name in ARRAY_DTYPES}
    try:
        stream.seek(0)
        with zipfile.ZipFile(stream, "r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(expected_members) or set(names) != expected_members:
                raise ValueError("invalid projection cache ZIP members")
            total_compressed = 0
            total_uncompressed = 0
            for info in infos:
                if info.flag_bits & 0x1:
                    raise ValueError("invalid projection cache encrypted ZIP member")
                if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise ValueError("invalid projection cache ZIP compression")
                if info.compress_size < 0 or info.file_size < 0:
                    raise ValueError("invalid projection cache ZIP member size")
                total_compressed += info.compress_size
                total_uncompressed += info.file_size
                if (
                    total_compressed > MAX_CACHE_COMPRESSED_BYTES
                    or total_uncompressed > MAX_CACHE_UNCOMPRESSED_BYTES
                ):
                    raise ValueError("invalid projection cache ZIP size exceeds limit")
                name = info.filename[:-4]
                _validate_npy_member(archive, info, name, metadata)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError(f"invalid projection cache NPZ archive: {exc}") from exc
    finally:
        stream.seek(0)


def load_projection_cache(
    output_dir: Path | str,
    expected_fingerprint: str,
    parameters: Mapping[str, object],
) -> ProjectionCache:
    output_path = Path(output_dir)
    metadata = _load_metadata(output_path / METADATA_NAME)
    expected_parameters = _canonical_json(parameters)
    try:
        stored_parameters = _canonical_json(metadata["parameters"])
    except ValueError as exc:
        raise ValueError("invalid projection cache metadata parameters") from exc
    if metadata["parameters_canonical"] != stored_parameters:
        raise ValueError("invalid projection cache parameter metadata disagreement")
    generation_path = output_path / metadata["generation_file"]
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(generation_path, open_flags)
        with _fdopen_owned(descriptor, "rb") as generation_stream:
            _validate_npz_stream(generation_stream, metadata)
            if (
                metadata["input_fingerprint"] != expected_fingerprint
                or stored_parameters != expected_parameters
            ):
                raise ValueError("stale projection cache")
            generation_stream.seek(0)
            with np.load(generation_stream, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in ARRAY_DTYPES}
    except FileNotFoundError as exc:
        raise ValueError("invalid projection cache generation file is missing") from exc
    except (OSError, ValueError) as exc:
        if isinstance(exc, ValueError) and (
            str(exc) == "stale projection cache"
            or str(exc).startswith("invalid projection cache")
        ):
            raise
        raise ValueError(f"invalid projection cache arrays: {exc}") from exc

    face_count = metadata["face_count"]
    top_k = metadata["top_k"]
    if (
        arrays["best_camera"].shape != (face_count,)
        or arrays["best_score"].shape != (face_count,)
    ):
        raise ValueError("projection cache face_count does not match best array shapes")
    expected_top_shape = (face_count, top_k)
    if (
        arrays["top_camera_ids"].shape != expected_top_shape
        or arrays["top_weights"].shape != expected_top_shape
    ):
        raise ValueError("projection cache top-k array shape mismatch")

    for array in arrays.values():
        array.setflags(write=False)
    try:
        return _projection_cache_from_owned(
            **arrays,
            input_fingerprint=metadata["input_fingerprint"],
            parameters=metadata["parameters"],
        )
    except ValueError as exc:
        raise ValueError(f"invalid projection cache semantics: {exc}") from exc


def prune_projection_cache_generations(
    output_dir: Path | str,
) -> tuple[Path, ...]:
    """Remove stale generations when callers guarantee no concurrent readers."""
    output_path = Path(output_dir)
    metadata = _load_metadata(output_path / METADATA_NAME)
    current_name = metadata["generation_file"]
    removed: list[Path] = []
    try:
        for path in sorted(output_path.iterdir(), key=lambda item: item.name):
            if path.name == current_name or GENERATION_RE.fullmatch(path.name) is None:
                continue
            try:
                mode = path.lstat().st_mode
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(mode):
                continue
            path.unlink()
            removed.append(path)
    finally:
        if removed:
            _fsync_directory(output_path)
    return tuple(removed)


def validate_cache_inputs(
    output_dir: Path | str,
    glb_path: Path | str,
    camera_json_path: Path | str,
    transform_json_path: Path | str,
    image_paths: Iterable[Path | str],
    parameters: Mapping[str, object],
    *,
    chunk_size: int = 1024 * 1024,
) -> ProjectionCache:
    fingerprint = build_input_fingerprint(
        glb_path, camera_json_path, transform_json_path, image_paths, parameters,
        chunk_size=chunk_size,
    )
    return load_projection_cache(output_dir, fingerprint, parameters)
