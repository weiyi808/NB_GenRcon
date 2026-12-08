"""CUDA face visibility rasterization for OpenCV camera coordinates."""

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray


DEFAULT_MAX_FACES_PER_PASS = 4_000_000
MAX_EXACT_LOCAL_FACE_ID = 2**24 - 1
MAX_SAFE_DEPTH_RATIO = 1e5
DEFAULT_MIN_NEAR = 1e-3
_CONTEXT_FACTORY_TOKEN = object()


@dataclass(frozen=True, init=False)
class RasterizerContext:
    """An nvdiffrast CUDA context bound to one concrete indexed device."""

    context: Any
    device: torch.device

    def __init__(
        self,
        context: Any,
        device: torch.device,
        *,
        _factory_token: object | None = None,
    ) -> None:
        if _factory_token is not _CONTEXT_FACTORY_TOKEN:
            raise TypeError(
                "RasterizerContext instances must be created by "
                "create_rasterizer_context()"
            )
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "device", device)


def _resolve_cuda_device(device: str | torch.device) -> torch.device:
    try:
        requested = torch.device(device)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"invalid CUDA device: {device}") from exc
    if requested.type != "cuda":
        raise ValueError("device must select CUDA for nvdiffrast rasterization")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for nvdiffrast rasterization")
    index = torch.cuda.current_device() if requested.index is None else requested.index
    if index < 0 or index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {index} is unavailable")
    return torch.device("cuda", index)


def create_rasterizer_context(
    device: str | torch.device = "cuda",
) -> RasterizerContext:
    """Create a reusable nvdiffrast context on a concrete CUDA device."""
    import nvdiffrast.torch as dr

    resolved = _resolve_cuda_device(device)
    with torch.cuda.device(resolved):
        context = dr.RasterizeCudaContext(device=resolved)
    return RasterizerContext(
        context=context,
        device=resolved,
        _factory_token=_CONTEXT_FACTORY_TOKEN,
    )


def _validate_resolution(resolution: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(resolution, (tuple, list)) or len(resolution) != 2:
        raise ValueError("resolution must be a (height, width) pair")
    if any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value <= 0
        for value in resolution
    ):
        raise ValueError("resolution height and width must be positive integers")
    return int(resolution[0]), int(resolution[1])


def _validate_positive_number(value: float, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _validate_plane(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    return _validate_positive_number(value, name)


def _validate_max_faces_per_pass(value: int) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value <= 0
        or value > MAX_EXACT_LOCAL_FACE_ID
    ):
        raise ValueError(
            "max_faces_per_pass must be an integer in "
            f"[1, {MAX_EXACT_LOCAL_FACE_ID}]"
        )
    return int(value)


def _validate_array_shapes(
    vertices_camera: ArrayLike | torch.Tensor,
    faces: ArrayLike | torch.Tensor,
    intrinsics_pixels: ArrayLike | torch.Tensor,
) -> tuple[Any, Any, Any]:
    vertices = (
        vertices_camera
        if torch.is_tensor(vertices_camera)
        else np.asarray(vertices_camera)
    )
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(
            f"vertices_camera must have shape (N, 3), got {tuple(vertices.shape)}"
        )
    if torch.is_tensor(vertices):
        if vertices.dtype == torch.bool or vertices.is_complex():
            raise ValueError("vertices_camera must contain real numeric values")
    else:
        if not np.issubdtype(vertices.dtype, np.number):
            raise ValueError("vertices_camera must contain numeric values")

    face_array = faces if torch.is_tensor(faces) else np.asarray(faces)
    if face_array.ndim != 2 or face_array.shape[1] != 3:
        raise ValueError(
            f"faces must have shape (M, 3), got {tuple(face_array.shape)}"
        )
    if torch.is_tensor(face_array):
        valid_face_dtype = face_array.dtype in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        )
    else:
        valid_face_dtype = np.issubdtype(
            face_array.dtype, np.integer
        ) and not np.issubdtype(face_array.dtype, np.bool_)
    if not valid_face_dtype:
        raise ValueError("faces must contain integer indices")

    intrinsics = (
        intrinsics_pixels
        if torch.is_tensor(intrinsics_pixels)
        else np.asarray(intrinsics_pixels)
    )
    if tuple(intrinsics.shape) != (3, 3):
        raise ValueError("intrinsics_pixels must be a finite 3x3 matrix")
    if torch.is_tensor(intrinsics):
        intrinsics_finite = bool(torch.isfinite(intrinsics).all().item())
    else:
        intrinsics_finite = bool(
            np.issubdtype(intrinsics.dtype, np.number)
            and np.isfinite(intrinsics).all()
        )
    if not intrinsics_finite:
        raise ValueError("intrinsics_pixels must be a finite 3x3 matrix")

    face_count = int(face_array.shape[0])
    vertex_count = int(vertices.shape[0])
    if face_count:
        if torch.is_tensor(face_array):
            minimum = int(face_array.min().item())
            maximum = int(face_array.max().item())
        else:
            minimum = int(face_array.min())
            maximum = int(face_array.max())
        if minimum < 0 or maximum >= vertex_count:
            raise ValueError("faces contain indices outside the vertex array")
    if face_count > np.iinfo(np.int32).max:
        raise ValueError("face count exceeds the int32 global face-ID output range")
    return vertices, face_array, intrinsics


def _referenced_depth_bounds(
    vertices: Any,
    faces: Any,
    max_faces_per_pass: int,
) -> tuple[float, float]:
    """Reduce referenced positive depths without materializing all 3F values."""
    minimum = float("inf")
    maximum = float("-inf")
    if torch.is_tensor(vertices) and torch.is_tensor(faces):
        if vertices.device != faces.device:
            raise ValueError("torch vertices_camera and faces must share a device")
        vertex_depths = vertices[:, 2]
        for start in range(0, int(faces.shape[0]), max_faces_per_pass):
            face_chunk = faces[start : start + max_faces_per_pass]
            indices = face_chunk.reshape(-1).to(dtype=torch.int64)
            depths = vertex_depths.index_select(0, indices)
            positive = depths[torch.isfinite(depths) & (depths > 0)]
            if positive.numel():
                minimum = min(minimum, float(positive.min().item()))
                maximum = max(maximum, float(positive.max().item()))
            del indices, depths, positive, face_chunk
    elif not torch.is_tensor(vertices) and not torch.is_tensor(faces):
        vertex_depths = np.asarray(vertices)[:, 2]
        face_array = np.asarray(faces)
        for start in range(0, int(face_array.shape[0]), max_faces_per_pass):
            face_chunk = face_array[start : start + max_faces_per_pass]
            indices = face_chunk.reshape(-1)
            depths = np.take(vertex_depths, indices)
            positive = depths[np.isfinite(depths) & (depths > 0)]
            if positive.size:
                minimum = min(minimum, float(positive.min()))
                maximum = max(maximum, float(positive.max()))
            del indices, depths, positive, face_chunk
    else:
        raise TypeError("vertices and faces must use the same array backend")
    if not np.isfinite(minimum):
        raise ValueError("referenced vertices have no positive finite depth")
    return minimum, maximum


def _validate_vertices_finite(vertices: Any) -> None:
    if torch.is_tensor(vertices):
        finite = bool(torch.isfinite(vertices).all().item())
    else:
        finite = bool(np.isfinite(vertices).all())
    if not finite:
        raise ValueError("vertices_camera must contain only finite values")


def _infer_planes(
    minimum_depth: float,
    maximum_depth: float,
    near: float | None,
    far: float | None,
    min_near: float,
) -> tuple[float, float]:
    if near is None:
        near = max(minimum_depth * 0.5, min_near)
    if far is None:
        far = maximum_depth * 2.0
    return _validate_depth_range(near, far)


def _validate_depth_range(near: float, far: float) -> tuple[float, float]:
    if not np.isfinite(far) or far <= near:
        raise ValueError("far must be finite and greater than near")
    ratio = far / near
    if ratio > MAX_SAFE_DEPTH_RATIO:
        raise ValueError(
            f"far/near ratio {ratio:g} exceeds safe limit {MAX_SAFE_DEPTH_RATIO:g}; "
            "supply explicit sane near and far planes"
        )
    return near, far


def _prepare_tensor(
    value: Any,
    *,
    dtype: torch.dtype,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if torch.is_tensor(value):
        if value.is_cuda and value.device != device:
            raise ValueError(
                f"CUDA {name} is on {value.device}, expected resolved device {device}"
            )
        return value.to(device=device, dtype=dtype).contiguous()
    return torch.as_tensor(
        np.ascontiguousarray(value), dtype=dtype, device=device
    ).contiguous()


def _resolve_context(
    context: RasterizerContext | None,
    device: torch.device,
) -> Any:
    if context is None:
        return create_rasterizer_context(device).context
    if not isinstance(context, RasterizerContext):
        raise TypeError(
            "context must be a RasterizerContext from create_rasterizer_context()"
        )
    if context.device != device:
        raise ValueError(
            f"context device {context.device} does not match requested device {device}"
        )
    return context.context


def _merge_face_id_chunk(
    output_depth: torch.Tensor,
    output_face_ids: torch.Tensor,
    local_depth: torch.Tensor,
    local_face_ids: torch.Tensor,
    face_offset: int,
) -> None:
    """Merge zero-based chunk IDs using smaller nvdiffrast z/w as nearer."""
    valid = local_face_ids >= 0
    wins = valid & torch.isfinite(local_depth) & (local_depth < output_depth)
    output_depth[wins] = local_depth[wins]
    output_face_ids[wins] = local_face_ids[wins] + face_offset


def rasterize_visible_faces(
    vertices_camera: ArrayLike | torch.Tensor,
    faces: ArrayLike | torch.Tensor,
    intrinsics_pixels: ArrayLike | torch.Tensor,
    resolution: tuple[int, int] = (512, 512),
    near: float | None = None,
    far: float | None = None,
    context: RasterizerContext | None = None,
    device: str | torch.device = "cuda",
    return_face_ids: bool = False,
    max_faces_per_pass: int = DEFAULT_MAX_FACES_PER_PASS,
    min_near: float = DEFAULT_MIN_NEAR,
) -> NDArray[np.bool_] | tuple[NDArray[np.bool_], NDArray[np.int32]]:
    """Return visible faces and optionally a top-down global face-ID image.

    Camera vertices use OpenCV coordinates (positive z, positive y down). The
    face-ID image uses zero-based global IDs and ``-1`` background. Each pass is
    limited to at most ``2**24 - 1`` faces because nvdiffrast emits local IDs as
    float32; global IDs are composed afterward as integers. Inferred planes use
    only referenced positive depths and enforce a maximum far/near ratio of
    ``1e5``. Supplying both planes skips depth inference entirely. Contexts must
    be created by :func:`create_rasterizer_context`.
    """
    height, width = _validate_resolution(resolution)
    max_faces_per_pass = _validate_max_faces_per_pass(max_faces_per_pass)
    min_near = _validate_positive_number(min_near, "min_near")
    near = _validate_plane(near, "near")
    far = _validate_plane(far, "far")
    vertices, face_array, intrinsics = _validate_array_shapes(
        vertices_camera, faces, intrinsics_pixels
    )

    face_count = int(face_array.shape[0])
    if face_count == 0:
        visible = np.zeros(0, dtype=np.bool_)
        if not return_face_ids:
            return visible
        return visible, np.full((height, width), -1, dtype=np.int32)

    explicit_planes = near is not None and far is not None
    if explicit_planes:
        _validate_vertices_finite(vertices)
        near, far = _validate_depth_range(near, far)
    vertices_are_torch = torch.is_tensor(vertices)
    faces_are_torch = torch.is_tensor(face_array)
    homogeneous_depth_inputs = (
        not vertices_are_torch
        and not faces_are_torch
        or vertices_are_torch
        and faces_are_torch
        and vertices.device == face_array.device
    )
    needs_prepared_depth_bounds = not explicit_planes and not homogeneous_depth_inputs
    if not explicit_planes and homogeneous_depth_inputs:
        with torch.inference_mode():
            minimum_depth, maximum_depth = _referenced_depth_bounds(
                vertices, face_array, max_faces_per_pass
            )
            _validate_vertices_finite(vertices)
            near, far = _infer_planes(
                minimum_depth, maximum_depth, near, far, min_near
            )
    cuda_device = _resolve_cuda_device(device)
    raster_context = _resolve_context(context, cuda_device)

    import nvdiffrast.torch as dr

    with torch.inference_mode():
        vertices_gpu = _prepare_tensor(
            vertices,
            dtype=torch.float32,
            device=cuda_device,
            name="vertices_camera",
        )
        faces_gpu = _prepare_tensor(
            face_array, dtype=torch.int32, device=cuda_device, name="faces"
        )
        intrinsics_gpu = _prepare_tensor(
            intrinsics,
            dtype=torch.float32,
            device=cuda_device,
            name="intrinsics_pixels",
        )
        if needs_prepared_depth_bounds:
            minimum_depth, maximum_depth = _referenced_depth_bounds(
                vertices_gpu, faces_gpu, max_faces_per_pass
            )
            _validate_vertices_finite(vertices_gpu)
            near, far = _infer_planes(
                minimum_depth, maximum_depth, near, far, min_near
            )

        x, y, z = vertices_gpu.unbind(dim=1)
        fx = intrinsics_gpu[0, 0]
        fy = intrinsics_gpu[1, 1]
        cx = intrinsics_gpu[0, 2]
        cy = intrinsics_gpu[1, 2]
        clip = torch.stack(
            (
                2.0 * fx / width * x + (2.0 * cx / width - 1.0) * z,
                -2.0 * fy / height * y + (1.0 - 2.0 * cy / height) * z,
                ((far + near) / (far - near)) * z
                - 2.0 * far * near / (far - near),
                z,
            ),
            dim=1,
        ).contiguous()

        output_depth = torch.full(
            (height, width), torch.inf, dtype=torch.float32, device=cuda_device
        )
        output_face_ids = torch.full(
            (height, width), -1, dtype=torch.int64, device=cuda_device
        )
        for start in range(0, face_count, max_faces_per_pass):
            face_chunk = faces_gpu[start : start + max_faces_per_pass]
            raster, _ = dr.rasterize(
                raster_context,
                clip[None],
                face_chunk,
                resolution=[height, width],
                grad_db=False,
            )
            local_face_ids = raster[0, :, :, 3].to(torch.int64) - 1
            _merge_face_id_chunk(
                output_depth,
                output_face_ids,
                raster[0, :, :, 2],
                local_face_ids,
                start,
            )

        output_face_ids = torch.flip(output_face_ids, dims=(0,))
        visible_ids = torch.unique(output_face_ids)
        visible_ids = visible_ids[visible_ids >= 0]
        visible = np.zeros(face_count, dtype=np.bool_)
        if visible_ids.numel():
            visible[visible_ids.cpu().numpy()] = True
        if not return_face_ids:
            return visible
        face_ids = output_face_ids.cpu().numpy().astype(np.int32, copy=False)
        return visible, face_ids
