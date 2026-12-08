"""Data contracts for texture projection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import trimesh
    from PIL.Image import Image as PILImage
    from trimesh.visual.material import PBRMaterial


FloatMatrix = NDArray[np.float64]
IntMatrix = NDArray[np.int64]


class _FrozenDict(dict):
    def _immutable(self, *args: object, **kwargs: object) -> None:
        raise TypeError("immutable JSON snapshot")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable


class _FrozenList(list):
    def _immutable(self, *args: object, **kwargs: object) -> None:
        raise TypeError("immutable JSON snapshot")

    __setitem__ = _immutable
    __delitem__ = _immutable
    __iadd__ = _immutable
    __imul__ = _immutable
    append = _immutable
    clear = _immutable
    extend = _immutable
    insert = _immutable
    pop = _immutable
    remove = _immutable
    reverse = _immutable
    sort = _immutable


def _freeze_json(value: object, path: str = "parameters") -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"{path} must contain only finite JSON numbers")
        return value
    if isinstance(value, Mapping):
        frozen = _FrozenDict()
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} JSON object keys must be strings")
            dict.__setitem__(frozen, key, _freeze_json(item, f"{path}.{key}"))
        return frozen
    if isinstance(value, (list, tuple)):
        frozen = _FrozenList()
        for item in value:
            list.append(frozen, _freeze_json(item, f"{path}[]"))
        return frozen
    raise ValueError(f"{path} must be JSON-compatible")


def thaw_json(value: object) -> Any:
    """Return ordinary JSON containers from an immutable JSON snapshot."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_json(item) for item in value]
    return value


_PROJECTION_CACHE_ADOPT_TOKEN = object()


def _snapshot_integer_array(value: object, name: str, adopt: bool) -> np.ndarray:
    candidate = np.asarray(value)
    if not np.issubdtype(candidate.dtype, np.integer):
        raise ValueError(f"{name} must contain integer camera ids")
    if candidate.size:
        limits = np.iinfo(np.int32)
        if candidate.min() < limits.min or candidate.max() > limits.max:
            raise ValueError(f"{name} camera ids must be int32-compatible")
    if adopt:
        if (
            candidate.dtype != np.dtype(np.int32)
            or not candidate.flags.owndata
            or candidate.flags.writeable
        ):
            raise ValueError(f"{name} cannot be adopted")
        return candidate
    array = np.array(candidate, dtype=np.int32, copy=True)
    array.setflags(write=False)
    return array


def _snapshot_float_array(value: object, name: str, adopt: bool) -> np.ndarray:
    candidate = np.asarray(value)
    if adopt:
        if (
            candidate.dtype != np.dtype(np.float32)
            or not candidate.flags.owndata
            or candidate.flags.writeable
        ):
            raise ValueError(f"{name} cannot be adopted")
        if not np.isfinite(candidate).all():
            raise ValueError(f"{name} must contain only finite values")
        if (candidate < 0).any():
            raise ValueError(f"{name} must be nonnegative")
        return candidate
    try:
        wide = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if not np.isfinite(wide).all():
        raise ValueError(f"{name} must contain only finite values")
    if (wide < 0).any():
        raise ValueError(f"{name} must be nonnegative")
    if (wide > np.finfo(np.float32).max).any():
        raise ValueError(f"{name} values must fit float32")
    array = np.array(wide, dtype=np.float32, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False, init=False)
class ProjectionCache:
    best_camera: NDArray[np.int32]
    best_score: NDArray[np.float32]
    top_camera_ids: NDArray[np.int32]
    top_weights: NDArray[np.float32]
    input_fingerprint: str
    parameters: Mapping[str, object]

    def __init__(
        self,
        best_camera: object,
        best_score: object,
        top_camera_ids: object,
        top_weights: object,
        input_fingerprint: str,
        parameters: Mapping[str, object],
    ) -> None:
        _initialize_projection_cache(
            self, best_camera, best_score, top_camera_ids, top_weights,
            input_fingerprint, parameters, adopt_token=None,
        )


def _initialize_projection_cache(
    cache: ProjectionCache,
    best_camera_value: object,
    best_score_value: object,
    top_camera_ids_value: object,
    top_weights_value: object,
    input_fingerprint: str,
    parameters: Mapping[str, object],
    *,
    adopt_token: object,
) -> None:
    adopt = adopt_token is _PROJECTION_CACHE_ADOPT_TOKEN
    best_camera = _snapshot_integer_array(best_camera_value, "best_camera", adopt)
    best_score = _snapshot_float_array(best_score_value, "best_score", adopt)
    top_camera_ids = _snapshot_integer_array(
        top_camera_ids_value, "top_camera_ids", adopt
    )
    top_weights = _snapshot_float_array(top_weights_value, "top_weights", adopt)

    if best_camera.ndim != 1 or best_score.ndim != 1:
        raise ValueError("best_camera and best_score must be 1D arrays")
    face_count = best_camera.shape[0]
    if best_score.shape[0] != face_count:
        raise ValueError("best arrays must have equal face count")
    if top_camera_ids.ndim != 2 or top_weights.ndim != 2:
        raise ValueError("top camera arrays must be 2D")
    if top_camera_ids.shape != top_weights.shape:
        raise ValueError("top arrays must have the same shape and face count")
    if top_camera_ids.shape[0] != face_count:
        raise ValueError("top arrays must have the same face count as best arrays")
    if top_camera_ids.shape[1] == 0:
        raise ValueError("top_k must be positive")
    if (best_camera < -1).any() or (top_camera_ids < -1).any():
        raise ValueError("camera ids must be -1 or nonnegative")
    invalid = top_camera_ids == -1
    if (top_weights[invalid] != 0).any() or (top_weights[~invalid] == 0).any():
        raise ValueError("invalid camera ids must be -1 with zero weight")
    if (np.maximum.accumulate(invalid, axis=1) & ~invalid).any():
        raise ValueError("invalid camera id slots must be trailing")
    sorted_ids = np.sort(top_camera_ids, axis=1)
    duplicate_ids = (
        (np.diff(sorted_ids, axis=1) == 0)
        & (sorted_ids[:, 1:] >= 0)
    )
    if duplicate_ids.any():
        raise ValueError("valid top camera ids must be unique per row")
    if (np.diff(top_weights, axis=1) > 0).any():
        raise ValueError("top_weights must be ordered nonincreasing")
    row_sums = top_weights.sum(axis=1, dtype=np.float64)
    nonzero_rows = row_sums > 0
    if not np.allclose(row_sums[nonzero_rows], 1.0, rtol=1e-5, atol=1e-6):
        raise ValueError("nonzero top_weights rows must be normalized")
    fallback_rows = ~nonzero_rows
    fallback_invalid = (
        (best_camera[fallback_rows] != -1).any()
        or (best_score[fallback_rows] != 0).any()
    )
    if fallback_invalid:
        raise ValueError("fallback rows require best_camera -1 and best_score zero")
    if (best_camera[nonzero_rows] != top_camera_ids[nonzero_rows, 0]).any():
        raise ValueError("best_camera must equal the first top_camera_id")
    if (best_score[nonzero_rows] <= 0).any():
        raise ValueError("valid rows require a positive best_score")
    if (
        not isinstance(input_fingerprint, str)
        or len(input_fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in input_fingerprint)
    ):
        raise ValueError("input_fingerprint must be a lowercase SHA-256 hex digest")
    if not isinstance(parameters, Mapping):
        raise ValueError("parameters must be a JSON object")

    object.__setattr__(cache, "best_camera", best_camera)
    object.__setattr__(cache, "best_score", best_score)
    object.__setattr__(cache, "top_camera_ids", top_camera_ids)
    object.__setattr__(cache, "top_weights", top_weights)
    object.__setattr__(cache, "input_fingerprint", input_fingerprint)
    object.__setattr__(cache, "parameters", _freeze_json(parameters))


def _projection_cache_from_owned(
    best_camera: NDArray[np.int32],
    best_score: NDArray[np.float32],
    top_camera_ids: NDArray[np.int32],
    top_weights: NDArray[np.float32],
    input_fingerprint: str,
    parameters: Mapping[str, object],
) -> ProjectionCache:
    cache = object.__new__(ProjectionCache)
    _initialize_projection_cache(
        cache, best_camera, best_score, top_camera_ids, top_weights,
        input_fingerprint, parameters, adopt_token=_PROJECTION_CACHE_ADOPT_TOKEN,
    )
    return cache


def finite_matrix(value: object, shape: tuple[int, int], name: str) -> FloatMatrix:
    """Return a floating matrix after strict shape and finiteness checks."""
    try:
        matrix = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric {shape[0]}x{shape[1]} matrix") from exc
    if matrix.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values")
    matrix.setflags(write=False)
    return matrix


@dataclass(frozen=True, eq=False)
class Camera:
    index: int
    image_path: Path
    intrinsics_norm: FloatMatrix
    extrinsics_c0: FloatMatrix
    width: int
    height: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "intrinsics_norm",
            finite_matrix(self.intrinsics_norm, (3, 3), "intrinsics_norm"),
        )
        object.__setattr__(
            self,
            "extrinsics_c0",
            finite_matrix(self.extrinsics_c0, (4, 4), "extrinsics_c0"),
        )
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera image dimensions must be positive")


@dataclass(frozen=True, eq=False)
class CameraBundle:
    cameras: tuple[Camera, ...]
    world_to_chunk0: FloatMatrix

    def __post_init__(self) -> None:
        object.__setattr__(self, "cameras", tuple(self.cameras))
        if not self.cameras:
            raise ValueError("camera bundle must contain at least one camera")
        object.__setattr__(
            self,
            "world_to_chunk0",
            finite_matrix(self.world_to_chunk0, (4, 4), "world_to_chunk0"),
        )


def _readonly_float_array(value: object, columns: int, name: str) -> FloatMatrix:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f"{name} must have shape (N, {columns}), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _readonly_faces(value: object) -> IntMatrix:
    array = np.asarray(value, dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"faces must have shape (N, 3), got {array.shape}")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class GeometryPart:
    name: str
    vertices_world: FloatMatrix
    faces: IntMatrix
    normals_world: FloatMatrix
    uv: FloatMatrix
    material: PBRMaterial
    base_color: PILImage
    vertex_offset: int
    face_offset: int

    def __post_init__(self) -> None:
        vertices = _readonly_float_array(self.vertices_world, 3, "vertices_world")
        faces = _readonly_faces(self.faces)
        normals = _readonly_float_array(self.normals_world, 3, "normals_world")
        uv = _readonly_float_array(self.uv, 2, "uv")
        if normals.shape != vertices.shape:
            raise ValueError("normals_world must have one normal per vertex")
        if uv.shape[0] != vertices.shape[0]:
            raise ValueError("uv must have one coordinate per vertex")
        if self.vertex_offset < 0 or self.face_offset < 0:
            raise ValueError("geometry offsets must be nonnegative")
        object.__setattr__(self, "vertices_world", vertices)
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "normals_world", normals)
        object.__setattr__(self, "uv", uv)
        if self.base_color.mode != "RGBA":
            raise ValueError("base_color must be an RGBA image")

    @property
    def vertex_count(self) -> int:
        return len(self.vertices_world)

    @property
    def face_count(self) -> int:
        return len(self.faces)


@dataclass(frozen=True, eq=False)
class LoadedScene:
    source_path: Path
    trimesh_scene: trimesh.Scene
    parts: tuple[GeometryPart, ...]
    vertex_count: int
    face_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_path", Path(self.source_path))
        object.__setattr__(self, "parts", tuple(self.parts))
        if self.vertex_count < 0 or self.face_count < 0:
            raise ValueError("scene counts must be nonnegative")
