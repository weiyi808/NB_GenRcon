"""Rasterize an existing UV atlas into world-space texel geometry."""

import colorsys
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Sequence

import numpy as np
import torch
import trimesh
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import distance_transform_edt
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .cameras import project_world_points
from .color import bilinear_sample, prepare_image
from .rasterizer import (
    RasterizerContext,
    _prepare_tensor,
    _resolve_cuda_device,
    _validate_resolution,
    create_rasterizer_context,
)
from .types import CameraBundle, GeometryPart


@dataclass(frozen=True)
class UvRaster:
    """Top-down face IDs and reconstructed world positions for atlas texels."""

    face_ids: NDArray[np.int32]
    positions_world: NDArray[np.float32]

    def __post_init__(self) -> None:
        for name in ("face_ids", "positions_world"):
            array = getattr(self, name)
            if not isinstance(array, np.ndarray) or not array.flags.owndata:
                raise ValueError(f"{name} must be an owned NumPy array")
            array.flags.writeable = False


_SEMANTIC_VALIDATION_CHUNK = 1_000_000
_PADDING_CORE_TILE = 512
_DIAGNOSTIC_CHUNK = 1_000_000
_GLB_VALIDATION_CHUNK = 65_536
_GLB_FLOAT_ATOL = 1e-6
_UNIT_NORMAL_ATOL = 1e-5  # Input and GLB round-trip unit-length tolerance.
_GLB_BASE_FRAME = "world"


@dataclass(frozen=True, eq=False, init=False)
class BakedAtlas:
    """Immutable atlas pixels and provenance for successfully projected texels."""

    atlas_rgba: NDArray[np.uint8]
    projected_mask: NDArray[np.bool_]
    source_camera: NDArray[np.int32]
    confidence: NDArray[np.float32]
    _atlas_storage: bytes = field(repr=False)
    _mask_storage: bytes = field(repr=False)
    _source_storage: bytes = field(repr=False)
    _confidence_storage: bytes = field(repr=False)

    def __init__(
        self,
        atlas_rgba: NDArray[np.uint8],
        projected_mask: NDArray[np.bool_],
        source_camera: NDArray[np.int32],
        confidence: NDArray[np.float32],
    ) -> None:
        arrays = _validate_baked_atlas_arrays(
            atlas_rgba,
            projected_mask,
            source_camera,
            confidence,
        )
        for name, storage_name, array in zip(
            ("atlas_rgba", "projected_mask", "source_camera", "confidence"),
            (
                "_atlas_storage",
                "_mask_storage",
                "_source_storage",
                "_confidence_storage",
            ),
            arrays,
        ):
            storage = array.tobytes(order="C")
            stored = np.frombuffer(storage, dtype=array.dtype).reshape(array.shape)
            object.__setattr__(self, storage_name, storage)
            object.__setattr__(self, name, stored)

    def __copy__(self) -> "BakedAtlas":
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> "BakedAtlas":
        memo[id(self)] = self
        return self

    def __reduce__(self) -> tuple[object, tuple[np.ndarray, ...]]:
        return (
            BakedAtlas,
            (
                self.atlas_rgba,
                self.projected_mask,
                self.source_camera,
                self.confidence,
            ),
        )


def _validate_baked_atlas_arrays(
    atlas_rgba: Any,
    projected_mask: Any,
    source_camera: Any,
    confidence: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = (atlas_rgba, projected_mask, source_camera, confidence)
    names = ("atlas_rgba", "projected_mask", "source_camera", "confidence")
    for name, value in zip(names, values):
        if not isinstance(value, np.ndarray):
            raise ValueError(f"{name} must be a NumPy array")

    if (
        atlas_rgba.dtype != np.uint8
        or atlas_rgba.ndim != 3
        or atlas_rgba.shape[2] != 4
    ):
        raise ValueError("atlas_rgba must be uint8 with shape (H, W, 4)")
    atlas_shape = atlas_rgba.shape[:2]
    expected = (
        (projected_mask, np.dtype(bool), "projected_mask"),
        (source_camera, np.dtype(np.int32), "source_camera"),
        (confidence, np.dtype(np.float32), "confidence"),
    )
    for array, dtype, name in expected:
        if array.dtype != dtype or array.shape != atlas_shape:
            raise ValueError(
                f"{name} must have dtype {dtype} and shape {atlas_shape}"
            )

    for start in range(0, projected_mask.size, _SEMANTIC_VALIDATION_CHUNK):
        stop = min(start + _SEMANTIC_VALIDATION_CHUNK, projected_mask.size)
        mask_chunk = projected_mask.flat[start:stop]
        source_chunk = source_camera.flat[start:stop]
        confidence_chunk = confidence.flat[start:stop]
        if not np.isfinite(confidence_chunk).all() or np.any(
            confidence_chunk < 0.0
        ):
            raise ValueError("confidence must contain finite nonnegative values")
        if np.any(source_chunk < -1):
            raise ValueError("source_camera values must be -1 or nonnegative")
        fallback = ~mask_chunk
        if np.any(fallback & (source_chunk != -1)) or np.any(
            fallback & (confidence_chunk != 0.0)
        ):
            raise ValueError("unprojected texels must use fallback provenance")
        if np.any(mask_chunk & (source_chunk < 0)) or np.any(
            mask_chunk & (confidence_chunk <= 0.0)
        ):
            raise ValueError(
                "projected texels require a camera and positive confidence"
            )
    return atlas_rgba, projected_mask, source_camera, confidence


_RASTERIZER_CONTEXTS: dict[torch.device, RasterizerContext] = {}


def _validate_inputs(
    uv: Any,
    faces: Any,
    vertices_world: Any,
) -> tuple[NDArray[np.float32], NDArray[np.int32], NDArray[np.float32]]:
    uv_array = np.asarray(uv)
    face_array = np.asarray(faces)
    vertex_array = np.asarray(vertices_world)

    if uv_array.ndim != 2 or uv_array.shape[1] != 2:
        raise ValueError(f"uv must have shape (V, 2), got {uv_array.shape}")
    if face_array.ndim != 2 or face_array.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {face_array.shape}")
    if vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
        raise ValueError(
            "vertices_world must have shape (V, 3), "
            f"got {vertex_array.shape}"
        )
    if uv_array.shape[0] != vertex_array.shape[0]:
        raise ValueError("uv and vertices_world must have the same vertex count")

    if uv_array.dtype != np.float32:
        raise ValueError("uv must have dtype float32")
    if face_array.dtype != np.int32:
        raise ValueError("faces must have dtype int32")
    if vertex_array.dtype != np.float32:
        raise ValueError("vertices_world must have dtype float32")

    if not np.isfinite(uv_array).all():
        raise ValueError("uv must contain only finite values")
    if not np.isfinite(vertex_array).all():
        raise ValueError("vertices_world must contain only finite values")
    if np.any(uv_array < 0.0) or np.any(uv_array > 1.0):
        raise ValueError("uv values must lie in [0, 1]")

    if face_array.shape[0]:
        if face_array.min() < 0 or face_array.max() >= uv_array.shape[0]:
            raise ValueError("faces contain indices outside the vertex arrays")

    return uv_array, face_array, vertex_array


def _background_raster(height: int, width: int) -> UvRaster:
    return UvRaster(
        face_ids=np.full((height, width), -1, dtype=np.int32),
        positions_world=np.full((height, width, 3), np.nan, dtype=np.float32),
    )


def _get_rasterizer_context(device: torch.device) -> RasterizerContext:
    context = _RASTERIZER_CONTEXTS.get(device)
    if context is None:
        context = create_rasterizer_context(device)
        _RASTERIZER_CONTEXTS[device] = context
    return context


def _copy_to_owned_numpy(
    tensor: torch.Tensor, dtype: np.dtype[Any]
) -> np.ndarray:
    output = np.empty(tuple(tensor.shape), dtype=dtype)
    torch.from_numpy(output).copy_(tensor)
    return output


def rasterize_uv_atlas(
    uv: NDArray[np.float32],
    faces: NDArray[np.int32],
    vertices_world: NDArray[np.float32],
    resolution: tuple[int, int],
    device: str | torch.device = "cuda",
) -> UvRaster:
    """Rasterize indexed UV triangles into a top-down atlas image."""
    height, width = _validate_resolution(resolution)
    uv_array, face_array, vertex_array = _validate_inputs(
        uv, faces, vertices_world
    )
    if face_array.shape[0] == 0:
        return _background_raster(height, width)

    cuda_device = _resolve_cuda_device(device)
    context = _get_rasterizer_context(cuda_device)

    import nvdiffrast.torch as dr

    with torch.inference_mode():
        uv_gpu = _prepare_tensor(
            uv_array, dtype=torch.float32, device=cuda_device, name="uv"
        )
        faces_gpu = _prepare_tensor(
            face_array, dtype=torch.int32, device=cuda_device, name="faces"
        )
        vertices_gpu = _prepare_tensor(
            vertex_array,
            dtype=torch.float32,
            device=cuda_device,
            name="vertices_world",
        )

        clip = torch.cat(
            (
                2.0 * uv_gpu - 1.0,
                torch.zeros_like(uv_gpu[:, :1]),
                torch.ones_like(uv_gpu[:, :1]),
            ),
            dim=1,
        ).contiguous()
        raster, _ = dr.rasterize(
            context.context,
            clip[None],
            faces_gpu,
            resolution=[height, width],
            grad_db=False,
        )
        positions, _ = dr.interpolate(vertices_gpu[None], raster, faces_gpu)

        face_ids_gpu = raster[0, :, :, 3].to(torch.int32) - 1
        positions_gpu = positions[0]
        face_ids_gpu = torch.flip(face_ids_gpu, dims=(0,))
        positions_gpu = torch.flip(positions_gpu, dims=(0,))
        positions_gpu = positions_gpu.masked_fill(
            (face_ids_gpu < 0).unsqueeze(-1), torch.nan
        )

        face_ids = _copy_to_owned_numpy(face_ids_gpu, np.dtype(np.int32))
        positions_world_out = _copy_to_owned_numpy(
            positions_gpu, np.dtype(np.float32)
        )

    return UvRaster(face_ids=face_ids, positions_world=positions_world_out)


def _validate_bake_inputs(
    raster: UvRaster,
    face_camera: Any,
    face_score: Any,
    original_atlas: Any,
    bundle: CameraBundle,
    sample_chunk: Any,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.uint8],
    dict[int, Any],
    int,
    tuple[int, ...],
]:
    if not isinstance(raster, UvRaster):
        raise ValueError("raster must be a UvRaster")
    face_ids = raster.face_ids
    positions = raster.positions_world
    if face_ids.dtype != np.int32 or face_ids.ndim != 2:
        raise ValueError("raster face IDs must be int32 with shape (H, W)")
    if positions.dtype != np.float32 or positions.shape != face_ids.shape + (3,):
        raise ValueError(
            "raster positions_world must be float32 with shape (H, W, 3)"
        )

    cameras = np.asarray(face_camera)
    scores = np.asarray(face_score)
    if cameras.dtype != np.int32 or cameras.ndim != 1:
        raise ValueError("face_camera must be int32 with shape (F,)")
    if scores.dtype != np.float32 or scores.ndim != 1:
        raise ValueError("face_score must be float32 with shape (F,)")
    if cameras.shape != scores.shape:
        raise ValueError("face_camera and face_score must have equal face counts")

    if (
        isinstance(sample_chunk, (bool, np.bool_))
        or not isinstance(sample_chunk, (int, np.integer))
        or sample_chunk <= 0
    ):
        raise ValueError("sample_chunk must be a positive integer")
    chunk_size = int(sample_chunk)

    if not isinstance(bundle, CameraBundle):
        raise ValueError("bundle must be a CameraBundle")
    cameras_by_id = {camera.index: camera for camera in bundle.cameras}

    selected_ids: set[int] = set()
    for start in range(0, cameras.size, chunk_size):
        stop = min(start + chunk_size, cameras.size)
        camera_chunk = cameras[start:stop]
        score_chunk = scores[start:stop]
        if np.any(camera_chunk < -1):
            raise ValueError("face_camera values must be -1 or nonnegative")
        if not np.isfinite(score_chunk).all() or np.any(score_chunk < 0.0):
            raise ValueError("face_score values must be finite and nonnegative")
        unknown_ids = sorted(
            {
                int(value)
                for value in camera_chunk
                if value >= 0 and int(value) not in cameras_by_id
            }
        )
        if unknown_ids:
            raise ValueError(
                f"face assignments contain {len(unknown_ids)} unknown camera IDs "
                f"in one validation block; first IDs: {unknown_ids[:5]}"
            )
        selected = camera_chunk[(camera_chunk >= 0) & (score_chunk > 0.0)]
        selected_ids.update(int(value) for value in np.unique(selected))

    if face_ids.size and (
        int(face_ids.min()) < -1
        or int(face_ids.max()) >= cameras.shape[0]
    ):
        raise ValueError("raster face IDs must be -1 or index the face arrays")

    if not isinstance(original_atlas, np.ndarray):
        raise ValueError("original_atlas must be a NumPy array")
    if (
        original_atlas.dtype != np.uint8
        or original_atlas.shape != face_ids.shape + (4,)
    ):
        raise ValueError(
            "original_atlas must be uint8 RGBA matching the raster dimensions"
        )
    atlas = np.array(original_atlas, copy=True)

    return (
        cameras,
        scores,
        atlas,
        cameras_by_id,
        chunk_size,
        tuple(sorted(selected_ids)),
    )


def _camera_candidate_offsets(
    face_ids_chunk: NDArray[np.int32],
    face_camera: NDArray[np.int32],
    face_score: NDArray[np.float32],
    camera_id: int,
) -> NDArray[np.intp]:
    covered_offsets = np.flatnonzero(face_ids_chunk >= 0)
    if not covered_offsets.size:
        return covered_offsets
    covered_faces = face_ids_chunk[covered_offsets]
    return covered_offsets[
        (face_camera[covered_faces] == camera_id)
        & (face_score[covered_faces] > 0.0)
    ]


def bake_best_view_atlas(
    raster: UvRaster,
    face_camera: NDArray[np.int32],
    face_score: NDArray[np.float32],
    original_atlas: NDArray[np.uint8],
    bundle: CameraBundle,
    sample_chunk: int = 1_000_000,
) -> BakedAtlas:
    """Sample each covered texel from its face's selected source camera."""
    (
        cameras,
        scores,
        atlas,
        cameras_by_id,
        chunk_size,
        selected_camera_ids,
    ) = _validate_bake_inputs(
        raster,
        face_camera,
        face_score,
        original_atlas,
        bundle,
        sample_chunk,
    )
    projected = np.zeros(raster.face_ids.shape, dtype=bool)
    source_camera = np.full(raster.face_ids.shape, -1, dtype=np.int32)
    confidence = np.zeros(raster.face_ids.shape, dtype=np.float32)

    flat_face_ids = raster.face_ids.ravel()
    flat_positions = raster.positions_world.reshape(-1, 3)
    flat_atlas = atlas.reshape(-1, 4)
    flat_projected = projected.ravel()
    flat_source = source_camera.ravel()
    flat_confidence = confidence.ravel()

    projected_count = 0
    for camera_id_value in selected_camera_ids:
        camera_id = int(camera_id_value)
        camera = cameras_by_id[camera_id]

        with Image.open(camera.image_path) as source:
            with source.convert("RGB") as rgb_image:
                if rgb_image.size != (camera.width, camera.height):
                    raise ValueError(
                        f"camera {camera_id} decoded image dimensions "
                        f"{rgb_image.size} do not match metadata "
                        f"{(camera.width, camera.height)}"
                    )
                prepared = prepare_image(np.asarray(rgb_image, dtype=np.uint8))
        image_height, image_width = prepared.pixels.shape[:2]

        for start in range(0, flat_face_ids.size, chunk_size):
            stop = min(start + chunk_size, flat_face_ids.size)
            face_ids_chunk = flat_face_ids[start:stop]
            candidate_offsets = _camera_candidate_offsets(
                face_ids_chunk, cameras, scores, camera_id
            )
            if not candidate_offsets.size:
                continue

            indices = start + candidate_offsets
            points = flat_positions[indices]
            finite_points = np.isfinite(points).all(axis=1)
            if not finite_points.any():
                continue

            finite_offsets = np.flatnonzero(finite_points)
            uv, depth = project_world_points(
                points[finite_points], camera, bundle.world_to_chunk0
            )
            valid = (
                np.isfinite(uv).all(axis=1)
                & np.isfinite(depth)
                & (depth > 0.0)
                & (uv[:, 0] >= 0.0)
                & (uv[:, 0] <= image_width - 1.0)
                & (uv[:, 1] >= 0.0)
                & (uv[:, 1] <= image_height - 1.0)
            )
            if not valid.any():
                continue

            valid_indices = indices[finite_offsets[valid]]
            sampled = bilinear_sample(prepared, uv[valid])
            flat_atlas[valid_indices, :3] = np.clip(
                np.rint(sampled), 0, 255
            ).astype(np.uint8)
            valid_faces = flat_face_ids[valid_indices]
            flat_projected[valid_indices] = True
            flat_source[valid_indices] = np.int32(camera_id)
            flat_confidence[valid_indices] = scores[valid_faces]
            projected_count += len(valid_indices)
        del prepared

    if projected_count == 0:
        raise ValueError("best-view bake produced zero projected texels")
    return BakedAtlas(atlas, projected, source_camera, confidence)


def pad_projected_texels(
    atlas_rgba: NDArray[np.uint8],
    projected_mask: NDArray[np.bool_],
    atlas_coverage: NDArray[np.bool_],
    padding_pixels: int,
    *,
    return_fill_mask: bool = False,
) -> NDArray[np.uint8] | tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """Extend projected RGB and optionally return the exact filled-texel mask."""
    if (
        not isinstance(atlas_rgba, np.ndarray)
        or atlas_rgba.dtype != np.uint8
        or atlas_rgba.ndim != 3
        or atlas_rgba.shape[2] != 4
    ):
        raise ValueError("atlas_rgba must be uint8 with shape (H, W, 4)")
    atlas_shape = atlas_rgba.shape[:2]
    for name, mask in (
        ("projected_mask", projected_mask),
        ("atlas_coverage", atlas_coverage),
    ):
        if (
            not isinstance(mask, np.ndarray)
            or mask.dtype != np.dtype(bool)
            or mask.shape != atlas_shape
        ):
            raise ValueError(
                f"{name} must be bool with shape {atlas_shape}"
            )
    if (
        isinstance(padding_pixels, (bool, np.bool_))
        or not isinstance(padding_pixels, (int, np.integer))
        or padding_pixels < 0
    ):
        raise ValueError("padding_pixels must be a nonnegative integer")
    if not isinstance(return_fill_mask, bool):
        raise ValueError("return_fill_mask must be a bool")

    if padding_pixels == 0:
        output = np.array(atlas_rgba, copy=True, order="C")
        if return_fill_mask:
            return output, np.zeros(atlas_shape, dtype=bool)
        return output
    if not projected_mask.any():
        raise ValueError("padding requires at least one projected texel")

    output = np.array(atlas_rgba, copy=True, order="C")
    fill_mask = np.zeros(atlas_shape, dtype=bool) if return_fill_mask else None
    height, width = atlas_shape
    radius = int(padding_pixels)
    for row_start in range(0, height, _PADDING_CORE_TILE):
        row_stop = min(row_start + _PADDING_CORE_TILE, height)
        halo_row_start = max(0, row_start - radius)
        halo_row_stop = min(height, row_stop + radius)
        for column_start in range(0, width, _PADDING_CORE_TILE):
            column_stop = min(column_start + _PADDING_CORE_TILE, width)
            halo_column_start = max(0, column_start - radius)
            halo_column_stop = min(width, column_stop + radius)
            projected_halo = projected_mask[
                halo_row_start:halo_row_stop,
                halo_column_start:halo_column_stop,
            ]
            if not projected_halo.any():
                continue

            unprojected_halo = ~projected_halo
            distances, nearest = distance_transform_edt(
                unprojected_halo, return_indices=True
            )
            core_rows = slice(
                row_start - halo_row_start,
                row_stop - halo_row_start,
            )
            core_columns = slice(
                column_start - halo_column_start,
                column_stop - halo_column_start,
            )
            fill = (
                atlas_coverage[
                    row_start:row_stop, column_start:column_stop
                ]
                & unprojected_halo[core_rows, core_columns]
            )
            fill &= distances[core_rows, core_columns] <= radius
            if fill.any():
                nearest_rows = nearest[0, core_rows, core_columns][fill]
                nearest_columns = nearest[1, core_rows, core_columns][fill]
                output_core = output[
                    row_start:row_stop, column_start:column_stop
                ]
                output_core[fill, :3] = atlas_rgba[
                    nearest_rows + halo_row_start,
                    nearest_columns + halo_column_start,
                    :3,
                ]
                if fill_mask is not None:
                    fill_mask[
                        row_start:row_stop, column_start:column_stop
                    ][fill] = True
            del distances, nearest, unprojected_halo, fill
    if fill_mask is not None:
        return output, fill_mask
    return output


def pad_texture_gutters(
    atlas_rgba: NDArray[np.uint8],
    atlas_coverage: NDArray[np.bool_],
    padding_pixels: int,
    *,
    return_fill_mask: bool = False,
) -> NDArray[np.uint8] | tuple[NDArray[np.uint8], NDArray[np.bool_]]:
    """Dilate final atlas RGB into uncovered UV gutters."""
    if (
        not isinstance(atlas_rgba, np.ndarray)
        or atlas_rgba.dtype != np.uint8
        or atlas_rgba.ndim != 3
        or atlas_rgba.shape[2] != 4
    ):
        raise ValueError("atlas_rgba must be uint8 with shape (H, W, 4)")
    atlas_shape = atlas_rgba.shape[:2]
    if (
        not isinstance(atlas_coverage, np.ndarray)
        or atlas_coverage.dtype != np.dtype(bool)
        or atlas_coverage.shape != atlas_shape
    ):
        raise ValueError(
            f"atlas_coverage must be bool with shape {atlas_shape}"
        )
    if (
        isinstance(padding_pixels, (bool, np.bool_))
        or not isinstance(padding_pixels, (int, np.integer))
        or padding_pixels < 0
    ):
        raise ValueError("padding_pixels must be a nonnegative integer")
    if not isinstance(return_fill_mask, bool):
        raise ValueError("return_fill_mask must be a bool")

    output = np.array(atlas_rgba, copy=True, order="C")
    fill_mask = np.zeros(atlas_shape, dtype=bool) if return_fill_mask else None
    if padding_pixels == 0:
        if fill_mask is not None:
            return output, fill_mask
        return output
    if not atlas_coverage.any():
        raise ValueError("gutter padding requires at least one covered texel")

    height, width = atlas_shape
    radius = int(padding_pixels)
    for row_start in range(0, height, _PADDING_CORE_TILE):
        row_stop = min(row_start + _PADDING_CORE_TILE, height)
        halo_row_start = max(0, row_start - radius)
        halo_row_stop = min(height, row_stop + radius)
        for column_start in range(0, width, _PADDING_CORE_TILE):
            column_stop = min(column_start + _PADDING_CORE_TILE, width)
            halo_column_start = max(0, column_start - radius)
            halo_column_stop = min(width, column_stop + radius)
            coverage_halo = atlas_coverage[
                halo_row_start:halo_row_stop,
                halo_column_start:halo_column_stop,
            ]
            if not coverage_halo.any():
                continue

            distances, nearest = distance_transform_edt(
                ~coverage_halo, return_indices=True
            )
            core_rows = slice(
                row_start - halo_row_start,
                row_stop - halo_row_start,
            )
            core_columns = slice(
                column_start - halo_column_start,
                column_stop - halo_column_start,
            )
            fill = ~coverage_halo[core_rows, core_columns]
            fill &= distances[core_rows, core_columns] <= radius
            if fill.any():
                nearest_rows = nearest[0, core_rows, core_columns][fill]
                nearest_columns = nearest[1, core_rows, core_columns][fill]
                output_core = output[
                    row_start:row_stop, column_start:column_stop
                ]
                output_core[fill, :3] = atlas_rgba[
                    nearest_rows + halo_row_start,
                    nearest_columns + halo_column_start,
                    :3,
                ]
                if fill_mask is not None:
                    fill_mask[
                        row_start:row_stop, column_start:column_stop
                    ][fill] = True
            del distances, nearest, fill
    if fill_mask is not None:
        return output, fill_mask
    return output


def _source_camera_colors(
    camera_ids: NDArray[np.int32],
) -> NDArray[np.uint8]:
    unique_ids, inverse = np.unique(camera_ids, return_inverse=True)
    palette = np.empty((unique_ids.size, 3), dtype=np.uint8)
    for index, camera_id in enumerate(unique_ids):
        hue = (int(camera_id) * 0.6180339887498949) % 1.0
        rgb = colorsys.hsv_to_rgb(hue, 0.65, 0.95)
        palette[index] = np.rint(np.asarray(rgb) * 255.0).astype(np.uint8)
    return palette[inverse]


def source_camera_diagnostic(
    source_camera: NDArray[np.int32],
    atlas_coverage: NDArray[np.bool_],
) -> NDArray[np.uint8]:
    """Render deterministic source-camera provenance as an owned RGBA image."""
    if (
        not isinstance(source_camera, np.ndarray)
        or source_camera.dtype != np.int32
        or source_camera.ndim != 2
    ):
        raise ValueError("source_camera must be int32 with shape (H, W)")
    if (
        not isinstance(atlas_coverage, np.ndarray)
        or atlas_coverage.dtype != np.dtype(bool)
        or atlas_coverage.shape != source_camera.shape
    ):
        raise ValueError(
            "atlas_coverage must be bool and match source_camera shape"
        )
    output = np.zeros(source_camera.shape + (4,), dtype=np.uint8)
    flat_source = source_camera.ravel()
    flat_coverage = atlas_coverage.ravel()
    flat_output = output.reshape(-1, 4)
    for start in range(0, flat_source.size, _DIAGNOSTIC_CHUNK):
        stop = min(start + _DIAGNOSTIC_CHUNK, flat_source.size)
        source_chunk = flat_source[start:stop]
        coverage_chunk = flat_coverage[start:stop]
        output_chunk = flat_output[start:stop]
        if np.any(source_chunk < -1):
            raise ValueError("source_camera values must be -1 or nonnegative")

        fallback = coverage_chunk & (source_chunk == -1)
        output_chunk[fallback] = [48, 48, 48, 255]
        valid = coverage_chunk & (source_chunk >= 0)
        if valid.any():
            output_chunk[valid, :3] = _source_camera_colors(
                source_chunk[valid]
            )
            output_chunk[valid, 3] = 255
    return output


class AtomicWriteError(OSError):
    """Atomic write failure with an explicit destination commit state."""

    def __init__(self, cause: BaseException, *, replaced: bool) -> None:
        state = (
            "committed but durability confirmation failed"
            if replaced
            else "failed before commit"
        )
        super().__init__(f"atomic write {state}: {cause}")
        self.replaced = replaced
        self.committed = replaced


def _best_effort_close(fd: int) -> None:
    try:
        os.close(fd)
    except BaseException:
        pass


def _best_effort_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except BaseException:
        pass


def _fdopen_owned(fd: int, mode: str, **kwargs: Any) -> Any:
    try:
        return os.fdopen(fd, mode, **kwargs)
    except BaseException:
        _best_effort_close(fd)
        raise


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_fd = os.open(path, flags)
    try:
        os.fsync(directory_fd)
    except BaseException:
        _best_effort_close(directory_fd)
        raise
    else:
        os.close(directory_fd)


def _mark_atomic_state(error: BaseException, replaced: bool) -> None:
    try:
        error.replaced = replaced  # type: ignore[attr-defined]
        error.committed = replaced  # type: ignore[attr-defined]
    except BaseException:
        pass


def _write_atomic(
    path: Path,
    mode: str,
    writer: Callable[[Any], None],
    *,
    validator: Callable[[Path], None] | None = None,
    temp_suffix: str = ".tmp",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=temp_suffix, dir=path.parent
    )
    temp_path = Path(temp_name)
    replaced = False
    try:
        if "b" in mode:
            stream = _fdopen_owned(fd, mode)
        else:
            stream = _fdopen_owned(
                fd, mode, encoding="utf-8", newline="\n"
            )
        with stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        if validator is not None:
            validator(temp_path)
        os.replace(temp_path, path)
        replaced = True
        _fsync_directory(path.parent)
    except BaseException as exc:
        if not replaced and not temp_path.exists():
            replaced = True
        _mark_atomic_state(exc, replaced)
        _best_effort_unlink(temp_path)
        if isinstance(exc, Exception):
            raise AtomicWriteError(exc, replaced=replaced) from exc
        raise


def _clone_material_with_atlas(
    source: PBRMaterial,
    atlas_rgba: NDArray[np.uint8],
) -> PBRMaterial:
    return PBRMaterial(
        name=source.name,
        emissiveFactor=source.emissiveFactor,
        emissiveTexture=source.emissiveTexture,
        baseColorFactor=source.baseColorFactor,
        metallicFactor=source.metallicFactor,
        roughnessFactor=source.roughnessFactor,
        normalTexture=source.normalTexture,
        occlusionTexture=source.occlusionTexture,
        baseColorTexture=Image.fromarray(atlas_rgba, mode="RGBA"),
        metallicRoughnessTexture=source.metallicRoughnessTexture,
        doubleSided=source.doubleSided,
        alphaMode=source.alphaMode,
        alphaCutoff=source.alphaCutoff,
    )


def _validate_float_roundtrip(
    actual: np.ndarray,
    expected: np.ndarray,
    columns: int,
    name: str,
    *,
    unit_vectors: bool = False,
) -> None:
    if actual.shape != (len(expected), columns):
        raise ValueError(f"temporary GLB has invalid {name} shape")
    for start in range(0, len(expected), _GLB_VALIDATION_CHUNK):
        stop = min(start + _GLB_VALIDATION_CHUNK, len(expected))
        actual_chunk = actual[start:stop]
        expected_chunk = np.asarray(expected[start:stop], dtype=np.float32)
        if not np.isfinite(actual_chunk).all():
            raise ValueError(f"temporary GLB contains nonfinite {name}")
        if not np.allclose(
            actual_chunk,
            expected_chunk,
            rtol=0.0,
            atol=_GLB_FLOAT_ATOL,
        ):
            raise ValueError(f"temporary GLB changed {name}")
        if unit_vectors:
            lengths = np.linalg.norm(actual_chunk, axis=1)
            if not np.allclose(
                lengths,
                1.0,
                rtol=0.0,
                atol=_UNIT_NORMAL_ATOL,
            ):
                raise ValueError("temporary GLB contains nonunit normals")


@dataclass(frozen=True)
class _TextureValidationSnapshot:
    present: bool
    mode: str | None = None
    size: tuple[int, int] | None = None
    pixel_digest: str | None = None


@dataclass(frozen=True)
class _PbrValidationSnapshot:
    name: str | None
    emissive_factor: tuple[float | int, ...] | None
    emissive_texture: _TextureValidationSnapshot
    base_color_factor: tuple[float | int, ...] | None
    metallic_factor: float | None
    roughness_factor: float | None
    normal_texture: _TextureValidationSnapshot
    occlusion_texture: _TextureValidationSnapshot
    base_color_texture: _TextureValidationSnapshot
    metallic_roughness_texture: _TextureValidationSnapshot
    double_sided: bool
    alpha_mode: str | None
    alpha_cutoff: float | None


def _update_pixel_digest(digest: Any, scalar_chunk: np.ndarray) -> None:
    digest.update(memoryview(scalar_chunk).cast("B"))


def _pixel_digest(pixels: np.ndarray, name: str) -> str:
    if not pixels.flags.c_contiguous:
        raise ValueError(f"{name} texture pixels must be C-contiguous")
    flat = pixels.reshape(-1)
    digest = hashlib.sha256()
    for start in range(0, flat.size, _GLB_VALIDATION_CHUNK):
        stop = min(start + _GLB_VALIDATION_CHUNK, flat.size)
        _update_pixel_digest(digest, flat[start:stop])
    return digest.hexdigest()


def _snapshot_texture(
    texture: object,
    name: str,
) -> _TextureValidationSnapshot:
    if texture is None:
        return _TextureValidationSnapshot(present=False)
    if not isinstance(texture, Image.Image):
        raise ValueError(f"{name} texture must be a PIL image")
    texture.load()
    pixels = np.asarray(texture)
    if pixels.size == 0:
        raise ValueError(f"{name} texture must be nonempty")
    return _TextureValidationSnapshot(
        present=True,
        mode=str(texture.mode),
        size=(int(texture.size[0]), int(texture.size[1])),
        pixel_digest=_pixel_digest(pixels, name),
    )


def _factor_tuple(value: object) -> tuple[float | int, ...] | None:
    if value is None:
        return None
    return tuple(np.asarray(value).reshape(-1).tolist())


def _optional_float(value: object) -> float | None:
    return None if value is None else float(value)


def _snapshot_material_contract(
    material: PBRMaterial,
    atlas_rgba: NDArray[np.uint8],
) -> _PbrValidationSnapshot:
    atlas_image = Image.fromarray(atlas_rgba, mode="RGBA")
    return _PbrValidationSnapshot(
        name=None if material.name is None else str(material.name),
        emissive_factor=_factor_tuple(material.emissiveFactor),
        emissive_texture=_snapshot_texture(
            material.emissiveTexture, "emissive"
        ),
        base_color_factor=_factor_tuple(material.baseColorFactor),
        metallic_factor=_optional_float(material.metallicFactor),
        roughness_factor=_optional_float(material.roughnessFactor),
        normal_texture=_snapshot_texture(material.normalTexture, "normal"),
        occlusion_texture=_snapshot_texture(
            material.occlusionTexture, "occlusion"
        ),
        base_color_texture=_snapshot_texture(atlas_image, "base color"),
        metallic_roughness_texture=_snapshot_texture(
            material.metallicRoughnessTexture, "metallic roughness"
        ),
        double_sided=bool(material.doubleSided),
        alpha_mode=(
            None if material.alphaMode is None else str(material.alphaMode)
        ),
        alpha_cutoff=_optional_float(material.alphaCutoff),
    )


def _validate_factor(
    actual: object,
    expected: tuple[float | int, ...] | None,
    name: str,
) -> None:
    if actual is None or expected is None:
        if actual is not None or expected is not None:
            raise ValueError(f"temporary GLB changed material {name}")
        return
    actual_array = np.asarray(actual).reshape(-1)
    expected_array = np.asarray(expected)
    if actual_array.shape != expected_array.shape or not np.allclose(
        actual_array,
        expected_array,
        rtol=0.0,
        atol=_GLB_FLOAT_ATOL,
    ):
        raise ValueError(f"temporary GLB changed material {name}")


def _validate_optional_float(
    actual: object,
    expected: float | None,
    name: str,
) -> None:
    if actual is None or expected is None:
        if actual is not None or expected is not None:
            raise ValueError(f"temporary GLB changed material {name}")
        return
    if not np.isclose(
        float(actual), expected, rtol=0.0, atol=_GLB_FLOAT_ATOL
    ):
        raise ValueError(f"temporary GLB changed material {name}")


def _validate_texture_snapshot(
    actual: object,
    expected: _TextureValidationSnapshot,
    name: str,
) -> None:
    actual_snapshot = _snapshot_texture(actual, name)
    if actual_snapshot != expected:
        raise ValueError(f"temporary GLB changed {name} texture")


def _validate_material(
    actual: object,
    expected: _PbrValidationSnapshot,
) -> None:
    if not isinstance(actual, PBRMaterial):
        raise ValueError("temporary GLB is missing a PBR material")

    scalar_fields = (
        ("name", actual.name, expected.name),
        ("doubleSided", actual.doubleSided, expected.double_sided),
        ("alphaMode", actual.alphaMode, expected.alpha_mode),
    )
    for name, actual_value, expected_value in scalar_fields:
        if actual_value != expected_value:
            raise ValueError(f"temporary GLB changed material {name}")
    _validate_factor(
        actual.emissiveFactor, expected.emissive_factor, "emissiveFactor"
    )
    _validate_factor(
        actual.baseColorFactor, expected.base_color_factor, "baseColorFactor"
    )
    _validate_optional_float(
        actual.metallicFactor, expected.metallic_factor, "metallicFactor"
    )
    _validate_optional_float(
        actual.roughnessFactor, expected.roughness_factor, "roughnessFactor"
    )
    _validate_optional_float(
        actual.alphaCutoff, expected.alpha_cutoff, "alphaCutoff"
    )
    texture_fields = (
        ("emissive", actual.emissiveTexture, expected.emissive_texture),
        ("normal", actual.normalTexture, expected.normal_texture),
        ("occlusion", actual.occlusionTexture, expected.occlusion_texture),
        (
            "base",
            actual.baseColorTexture,
            expected.base_color_texture,
        ),
        (
            "metallic roughness",
            actual.metallicRoughnessTexture,
            expected.metallic_roughness_texture,
        ),
    )
    for name, actual_texture, expected_texture in texture_fields:
        _validate_texture_snapshot(actual_texture, expected_texture, name)


def _validate_exported_glb(
    temp_path: Path,
    expected_part: GeometryPart,
    expected_material: _PbrValidationSnapshot,
) -> None:
    scene = trimesh.load(temp_path, force="scene", process=False)
    if not isinstance(scene, trimesh.Scene) or len(scene.geometry) != 1:
        raise ValueError("temporary GLB must contain exactly one geometry")

    if scene.graph.base_frame != _GLB_BASE_FRAME:
        raise ValueError("temporary GLB changed graph base frame")
    expected_nodes = {_GLB_BASE_FRAME, expected_part.name}
    if set(scene.graph.nodes) != expected_nodes:
        raise ValueError("temporary GLB changed graph node name set")
    if list(scene.geometry) != [expected_part.name]:
        raise ValueError("temporary GLB changed geometry name")
    nodes = list(scene.graph.nodes_geometry)
    if len(nodes) != 1 or nodes[0] != expected_part.name:
        raise ValueError("temporary GLB changed geometry node name")
    parents = scene.graph.transforms.parents
    # Trimesh 5 omits the legacy root self-parent entry.
    if (
        parents.get(_GLB_BASE_FRAME, _GLB_BASE_FRAME) != _GLB_BASE_FRAME
        or parents.get(expected_part.name) != _GLB_BASE_FRAME
        or set(parents) not in ({expected_part.name}, expected_nodes)
    ):
        raise ValueError("temporary GLB changed graph parent relationship")
    edge = scene.graph.transforms.edge_data.get(
        (_GLB_BASE_FRAME, expected_part.name)
    )
    if edge is None or edge.get("geometry") != expected_part.name:
        raise ValueError("temporary GLB graph references the wrong geometry name")
    transform = np.asarray(edge.get("matrix"))
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(
            transform,
            np.eye(4),
            rtol=0.0,
            atol=_GLB_FLOAT_ATOL,
        )
    ):
        raise ValueError("temporary GLB changed geometry transform")

    geometry = scene.geometry[expected_part.name]
    vertices = np.asarray(geometry.vertices)
    faces = np.asarray(geometry.faces)
    expected_faces = np.asarray(expected_part.faces)
    if len(vertices) != expected_part.vertex_count or len(faces) != len(
        expected_faces
    ):
        raise ValueError("temporary GLB geometry counts do not match source")
    if faces.shape != expected_faces.shape:
        raise ValueError("temporary GLB has invalid face shape")
    for start in range(0, len(faces), _GLB_VALIDATION_CHUNK):
        stop = min(start + _GLB_VALIDATION_CHUNK, len(faces))
        face_chunk = faces[start:stop]
        if np.any(face_chunk < 0) or np.any(face_chunk >= len(vertices)):
            raise ValueError("temporary GLB faces contain invalid vertex indices")
        if not np.array_equal(face_chunk, expected_faces[start:stop]):
            raise ValueError("temporary GLB changed face indices")

    _validate_float_roundtrip(
        vertices,
        np.asarray(expected_part.vertices_world),
        3,
        "vertices",
    )
    normals = np.asarray(geometry.vertex_normals)
    _validate_float_roundtrip(
        normals,
        np.asarray(expected_part.normals_world),
        3,
        "normals",
        unit_vectors=True,
    )
    uv_value = getattr(geometry.visual, "uv", None)
    if uv_value is None:
        raise ValueError("temporary GLB is missing UV coordinates")
    _validate_float_roundtrip(
        np.asarray(uv_value),
        np.asarray(expected_part.uv),
        2,
        "UV coordinates",
    )
    _validate_material(
        getattr(geometry.visual, "material", None),
        expected_material,
    )


def _validate_geometry_part_contract(part: GeometryPart) -> None:
    vertices = np.asarray(part.vertices_world)
    faces = np.asarray(part.faces)
    normals = np.asarray(part.normals_world)
    uv = np.asarray(part.uv)
    if not isinstance(part.name, str) or not part.name:
        raise ValueError("GeometryPart name must be nonempty")
    if vertices.shape[0] == 0 or faces.shape[0] == 0:
        raise ValueError("GeometryPart geometry must be nonempty")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("GeometryPart faces contain invalid vertex indices")
    if (
        vertices.shape != (len(vertices), 3)
        or normals.shape != vertices.shape
        or uv.shape != (len(vertices), 2)
    ):
        raise ValueError("GeometryPart has invalid vertices, normals, or UVs")
    for start in range(0, len(vertices), _GLB_VALIDATION_CHUNK):
        stop = min(start + _GLB_VALIDATION_CHUNK, len(vertices))
        vertex_chunk = vertices[start:stop]
        normal_chunk = normals[start:stop]
        uv_chunk = uv[start:stop]
        if (
            not np.isfinite(vertex_chunk).all()
            or not np.isfinite(normal_chunk).all()
            or not np.isfinite(uv_chunk).all()
        ):
            raise ValueError(
                "GeometryPart has invalid vertices, normals, or UVs"
            )
        lengths = np.linalg.norm(normal_chunk, axis=1)
        if not np.allclose(
            lengths,
            1.0,
            rtol=0.0,
            atol=_UNIT_NORMAL_ATOL,
        ):
            raise ValueError(
                "GeometryPart normals must be unit length within 1e-5"
            )


def export_textured_part_glb(
    path: str | Path,
    parts: Sequence[GeometryPart],
    atlas_rgba: NDArray[np.uint8],
) -> None:
    """Export one geometry part with a replacement RGBA base-color atlas."""
    try:
        target = Path(path)
    except (TypeError, ValueError) as exc:
        raise ValueError("path must identify a GLB file target") from exc
    if target.suffix.lower() != ".glb" or (
        target.exists() and not target.is_file()
    ):
        raise ValueError("path must identify a .glb file target")
    if (
        not isinstance(atlas_rgba, np.ndarray)
        or atlas_rgba.dtype != np.uint8
        or atlas_rgba.ndim != 3
        or atlas_rgba.shape[2] != 4
        or atlas_rgba.shape[0] == 0
        or atlas_rgba.shape[1] == 0
    ):
        raise ValueError("atlas_rgba must be nonempty uint8 with shape (H, W, 4)")
    if isinstance(parts, (str, bytes)) or not isinstance(parts, Sequence):
        raise ValueError("parts must be a sequence containing exactly one GeometryPart")
    if len(parts) != 1:
        raise ValueError("parts must contain exactly one GeometryPart")
    part = parts[0]
    if not isinstance(part, GeometryPart):
        raise ValueError("parts must contain exactly one GeometryPart")
    if not isinstance(part.material, PBRMaterial):
        raise ValueError("GeometryPart material must be a PBRMaterial")
    _validate_geometry_part_contract(part)

    atlas_snapshot = np.array(
        atlas_rgba, dtype=np.uint8, copy=True, order="C"
    )
    atlas_snapshot.flags.writeable = False
    material = _clone_material_with_atlas(part.material, atlas_snapshot)
    material_snapshot = _snapshot_material_contract(
        material, atlas_snapshot
    )
    visual = TextureVisuals(uv=part.uv, material=material)
    mesh = trimesh.Trimesh(
        vertices=part.vertices_world,
        faces=part.faces,
        vertex_normals=part.normals_world,
        visual=visual,
        process=False,
        maintain_order=True,
    )
    scene = trimesh.Scene()
    scene.add_geometry(
        mesh,
        node_name=part.name,
        geom_name=part.name,
        transform=np.eye(4),
    )

    def write_glb(stream: Any) -> None:
        payload = trimesh.exchange.gltf.export_glb(
            scene,
            include_normals=True,
            unitize_normals=False,
        )
        if not isinstance(payload, bytes):
            raise ValueError("trimesh GLB export did not return bytes")
        stream.write(payload)

    _write_atomic(
        target,
        "w+b",
        write_glb,
        validator=lambda temp_path: _validate_exported_glb(
            temp_path, part, material_snapshot
        ),
        temp_suffix=".glb",
    )


def write_png_atomic(path: str | Path, array: NDArray[np.uint8]) -> None:
    """Atomically write a validated grayscale, RGB, or RGBA PNG."""
    if not isinstance(array, np.ndarray) or array.dtype != np.uint8:
        raise ValueError("PNG array must be a uint8 NumPy array")
    if array.ndim == 2:
        pass
    elif array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(
            "PNG array must have shape (H, W), (H, W, 3), or (H, W, 4)"
        )

    image = Image.fromarray(array)
    _write_atomic(
        Path(path),
        "w+b",
        lambda stream: image.save(stream, format="PNG"),
    )


def write_json_atomic(path: str | Path, report: Any) -> None:
    """Atomically write a deterministic UTF-8 JSON report."""
    def write_report(stream: Any) -> None:
        json.dump(
            report,
            stream,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        stream.write("\n")

    _write_atomic(Path(path), "w", write_report)
