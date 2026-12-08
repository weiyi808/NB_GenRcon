"""Memory-bounded best-view vertex-color PLY preview generation."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterator, Mapping

import numpy as np
import torch
from PIL import Image

from .cameras import project_world_points
from .color import (
    bilinear_sample,
    border_confidence,
    laplacian_sharpness_map,
    prepare_image,
)
from .rasterizer import create_rasterizer_context, rasterize_visible_faces
from .scoring import face_scores
from .types import CameraBundle, LoadedScene


DEFAULT_FACE_CHUNK = 1_000_000
DEFAULT_VERTEX_CHUNK = 1_000_000
ProgressCallback = Callable[[dict[str, int | float]], None]


@dataclass(frozen=True, eq=False)
class CameraFaceObservation:
    camera_id: int
    visible_face_ids: np.ndarray
    face_scores: np.ndarray


def glb_zup_to_original_world(vertices_glb: np.ndarray) -> np.ndarray:
    """Undo the z-up GLB export mapping: glb=(world.x, world.z, -world.y)."""
    vertices = np.asarray(vertices_glb)
    if vertices.dtype != np.float32 or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices_glb must be float32 with shape (V, 3)")
    world = np.empty_like(vertices)
    world[:, 0] = vertices[:, 0]
    world[:, 1] = -vertices[:, 2]
    world[:, 2] = vertices[:, 1]
    return world


def select_scene_parts(scene: LoadedScene, part_name: str) -> LoadedScene:
    """Return all exact-name geometry instances with rebased stable offsets."""
    if not isinstance(part_name, str) or not part_name:
        raise ValueError("part_name must be a nonempty string")
    selected_parts = []
    vertex_offset = 0
    face_offset = 0
    for part in scene.parts:
        if part.name != part_name:
            continue
        selected = replace(
            part,
            vertex_offset=vertex_offset,
            face_offset=face_offset,
        )
        selected_parts.append(selected)
        vertex_offset += selected.vertex_count
        face_offset += selected.face_count
    if not selected_parts:
        raise ValueError(f"geometry part {part_name!r} not found in {scene.source_path}")
    return LoadedScene(
        source_path=scene.source_path,
        trimesh_scene=scene.trimesh_scene,
        parts=tuple(selected_parts),
        vertex_count=vertex_offset,
        face_count=face_offset,
    )


def build_compact_scene_arrays(
    scene: LoadedScene,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build compact global geometry and original-material fallback colors."""
    int32_max = np.iinfo(np.int32).max
    if scene.vertex_count > int32_max or scene.face_count > int32_max:
        raise ValueError("scene vertex and face counts must fit int32")

    vertices = np.empty((scene.vertex_count, 3), dtype=np.float32)
    faces = np.empty((scene.face_count, 3), dtype=np.int32)
    colors = np.empty((scene.vertex_count, 3), dtype=np.uint8)
    next_vertex = 0
    next_face = 0
    for part in scene.parts:
        if part.vertex_offset != next_vertex or part.face_offset != next_face:
            raise ValueError("scene parts must have stable contiguous offsets")
        vertex_stop = next_vertex + part.vertex_count
        face_stop = next_face + part.face_count
        if vertex_stop > scene.vertex_count or face_stop > scene.face_count:
            raise ValueError("scene part offsets exceed declared counts")
        if part.face_count:
            local_min = int(part.faces.min())
            local_max = int(part.faces.max())
            if local_min < 0 or local_max >= part.vertex_count:
                raise ValueError(f"part {part.name!r} has invalid face indices")
            if local_max + next_vertex > int32_max:
                raise ValueError("global face indices must fit int32")

        np.copyto(vertices[next_vertex:vertex_stop], part.vertices_world, casting="unsafe")
        np.add(
            part.faces,
            next_vertex,
            out=faces[next_face:face_stop],
            casting="unsafe",
        )
        with part.base_color.convert("RGB") as rgb_image:
            pixels = np.asarray(rgb_image, dtype=np.uint8)
            height, width = pixels.shape[:2]
            pixel_uv = np.empty((part.vertex_count, 2), dtype=np.float64)
            pixel_uv[:, 0] = part.uv[:, 0] * (width - 1)
            pixel_uv[:, 1] = (1.0 - part.uv[:, 1]) * (height - 1)
            sampled = bilinear_sample(pixels, pixel_uv)
            colors[next_vertex:vertex_stop] = np.clip(
                np.rint(sampled), 0, 255
            ).astype(np.uint8)
        del pixels, pixel_uv, sampled
        next_vertex = vertex_stop
        next_face = face_stop

    if next_vertex != scene.vertex_count or next_face != scene.face_count:
        raise ValueError("scene declared counts do not match its parts")
    return vertices, faces, colors


def _validate_quick_parameters(
    raster_size: int,
    max_cameras: int | None,
    near: float,
    far: float,
) -> tuple[int, int | None, float, float]:
    if isinstance(raster_size, bool) or not isinstance(raster_size, (int, np.integer)) or raster_size <= 0:
        raise ValueError("raster_size must be a positive integer")
    if max_cameras is not None and (
        isinstance(max_cameras, bool)
        or not isinstance(max_cameras, (int, np.integer))
        or max_cameras <= 0
    ):
        raise ValueError("max_cameras must be a positive integer or None")
    try:
        near_value = float(near)
        far_value = float(far)
    except (TypeError, ValueError) as exc:
        raise ValueError("near and far must be positive finite numbers") from exc
    if (
        not np.isfinite(near_value)
        or not np.isfinite(far_value)
        or near_value <= 0.0
        or far_value <= near_value
        or far_value / near_value > 1e5
    ):
        raise ValueError("near/far must satisfy 0 < near < far and far/near <= 1e5")
    return int(raster_size), None if max_cameras is None else int(max_cameras), near_value, far_value


def _visible_face_scores(
    vertices_camera: torch.Tensor,
    faces_gpu: torch.Tensor,
    visible_ids: np.ndarray,
    camera,
    rgb_pixels: np.ndarray,
    flat_surface_score_floor: float = 0.0,
) -> np.ndarray:
    """Score only raster-visible faces; incidence is absolute for two-sided mesh."""
    ids_gpu = torch.as_tensor(visible_ids, dtype=torch.int64, device=vertices_camera.device)
    with torch.inference_mode():
        triangles = vertices_camera[faces_gpu[ids_gpu].to(torch.int64)]
        intrinsics = torch.as_tensor(
            np.diag([camera.width, camera.height, 1.0]) @ camera.intrinsics_norm,
            dtype=torch.float32,
            device=vertices_camera.device,
        )
        projected_h = torch.matmul(triangles, intrinsics.T)
        projected = projected_h[..., :2] / projected_h[..., 2:3]
        edge_a = projected[:, 1] - projected[:, 0]
        edge_b = projected[:, 2] - projected[:, 0]
        area = 0.5 * torch.abs(edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0])

        edge_3d_a = triangles[:, 1] - triangles[:, 0]
        edge_3d_b = triangles[:, 2] - triangles[:, 0]
        normals = torch.linalg.cross(edge_3d_a, edge_3d_b, dim=1)
        centroids_camera = triangles.mean(dim=1)
        normal_length = torch.linalg.vector_norm(normals, dim=1)
        view_length = torch.linalg.vector_norm(centroids_camera, dim=1)
        incidence = torch.abs((normals * -centroids_camera).sum(dim=1)) / torch.clamp(
            normal_length * view_length, min=torch.finfo(torch.float32).tiny
        )
        centroid_uv = projected.mean(dim=1)
        positive = (triangles[..., 2] > 0.0).all(dim=1)
        finite = (
            torch.isfinite(projected).all(dim=(1, 2))
            & torch.isfinite(area)
            & torch.isfinite(incidence)
        )

    uv = centroid_uv.cpu().numpy()
    area_cpu = area.cpu().numpy()
    incidence_cpu = incidence.cpu().numpy()
    valid_cpu = (positive & finite).cpu().numpy()
    sharpness_map = laplacian_sharpness_map(rgb_pixels)
    sharpness = bilinear_sample(sharpness_map, uv) + flat_surface_score_floor
    border = border_confidence(uv, camera.width, camera.height, 0.02)
    inside = (
        (uv[:, 0] >= 0.0)
        & (uv[:, 0] <= camera.width - 1.0)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] <= camera.height - 1.0)
    )
    return face_scores(
        valid_cpu & inside,
        area_cpu,
        incidence_cpu,
        sharpness,
        border,
    )


def iter_camera_face_observations(
    vertices: np.ndarray,
    faces: np.ndarray,
    bundle: CameraBundle,
    raster_size: int,
    max_cameras: int | None,
    near: float,
    far: float,
    device: str | torch.device,
    recover_subpixel: bool = False,
    subpixel_depth_rtol: float = 1e-5,
    flat_surface_score_floor: float = 0.0,
) -> Iterator[CameraFaceObservation]:
    """Yield one owned visible-face score snapshot per camera."""
    raster_size, max_cameras, near, far = _validate_quick_parameters(
        raster_size, max_cameras, near, far
    )
    cameras = sorted(bundle.cameras, key=lambda camera: camera.index)
    if len({camera.index for camera in cameras}) != len(cameras):
        raise ValueError("camera indices must be unique")
    if any(
        camera.index < 0 or camera.index > np.iinfo(np.int32).max
        for camera in cameras
    ):
        raise ValueError("camera indices must be nonnegative and int32-compatible")
    if max_cameras is not None:
        cameras = cameras[:max_cameras]

    vertices_gpu = torch.as_tensor(vertices, dtype=torch.float32, device=device)
    faces_gpu = torch.as_tensor(faces, dtype=torch.int32, device=device)
    context = create_rasterizer_context(device)
    for camera in cameras:
        camera_transform = torch.as_tensor(
            camera.extrinsics_c0 @ bundle.world_to_chunk0,
            dtype=torch.float32,
            device=vertices_gpu.device,
        )
        with torch.inference_mode():
            vertices_camera = (
                vertices_gpu @ camera_transform[:3, :3].T
                + camera_transform[:3, 3]
            )
        raster_intrinsics = torch.as_tensor(
            np.diag([raster_size, raster_size, 1.0])
            @ camera.intrinsics_norm,
            dtype=torch.float32,
            device=vertices_gpu.device,
        )
        visible_mask, face_id_image = rasterize_visible_faces(
            vertices_camera,
            faces_gpu,
            raster_intrinsics,
            resolution=(raster_size, raster_size),
            near=near,
            far=far,
            context=context,
            device=device,
            return_face_ids=True,
        )
        del visible_mask
        raster_ids = face_id_image.ravel()
        visible_ids = np.unique(raster_ids[raster_ids >= 0]).astype(
            np.int32, copy=False
        )
        if recover_subpixel:
            from .subpixel import recover_subpixel_faces
            visible_ids = recover_subpixel_faces(
                vertices_camera.cpu().numpy(), faces,
                raster_intrinsics.cpu().numpy(), face_id_image, visible_ids, subpixel_depth_rtol,
            )
        if len(visible_ids):
            with Image.open(camera.image_path) as source:
                with source.convert("RGB") as rgb_image:
                    rgb_pixels = np.asarray(rgb_image, dtype=np.uint8)
                    scores = _visible_face_scores(
                        vertices_camera,
                        faces_gpu,
                        visible_ids,
                        camera,
                        rgb_pixels,
                        flat_surface_score_floor=flat_surface_score_floor,
                    )
        else:
            scores = np.empty(0, dtype=np.float32)
        visible_snapshot = np.array(
            visible_ids, dtype=np.int32, copy=True, order="C"
        )
        score_snapshot = np.array(
            scores, dtype=np.float32, copy=True, order="C"
        )
        visible_snapshot.setflags(write=False)
        score_snapshot.setflags(write=False)
        yield CameraFaceObservation(
            int(camera.index), visible_snapshot, score_snapshot
        )
        del vertices_camera, face_id_image, raster_ids, visible_ids, scores


def _quick_best_view_assignments_compact(
    vertices: np.ndarray,
    faces: np.ndarray,
    bundle: CameraBundle,
    raster_size: int,
    max_cameras: int | None,
    near: float,
    far: float,
    device: str | torch.device,
    progress: ProgressCallback | None,
) -> tuple[np.ndarray, np.ndarray]:
    raster_size, max_cameras, near, far = _validate_quick_parameters(
        raster_size, max_cameras, near, far
    )
    best_camera = np.full(len(faces), -1, dtype=np.int32)
    best_score = np.zeros(len(faces), dtype=np.float32)
    started = time.perf_counter()

    camera_count = min(len(bundle.cameras), max_cameras or len(bundle.cameras))
    for camera_number, observation in enumerate(
        iter_camera_face_observations(
            vertices, faces, bundle, raster_size, max_cameras,
            near, far, device
        ),
        start=1,
    ):
        visible_ids = observation.visible_face_ids
        scores = observation.face_scores
        improved_count = 0
        if len(visible_ids):
            current_scores = best_score[visible_ids]
            current_cameras = best_camera[visible_ids]
            improved = (scores > current_scores) | (
                (scores == current_scores)
                & (scores > 0.0)
                & (
                    (current_cameras < 0)
                    | (observation.camera_id < current_cameras)
                )
            )
            improved_ids = visible_ids[improved]
            best_score[improved_ids] = scores[improved]
            best_camera[improved_ids] = np.int32(observation.camera_id)
            improved_count = int(improved.sum())
        if progress is not None:
            progress(
                {
                    "camera_number": camera_number,
                    "camera_count": camera_count,
                    "camera_id": int(observation.camera_id),
                    "visible_faces": int(len(visible_ids)),
                    "improved_assignments": improved_count,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
    return best_camera, best_score


def quick_best_view_assignments(
    scene: LoadedScene,
    bundle: CameraBundle,
    raster_size: int = 512,
    max_cameras: int | None = None,
    near: float = 0.01,
    far: float = 1000.0,
    device: str | torch.device = "cuda",
    progress: ProgressCallback | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select one best source camera per face with bounded sequential state."""
    vertices, faces, fallback = build_compact_scene_arrays(scene)
    del fallback
    return _quick_best_view_assignments_compact(
        vertices,
        faces,
        bundle,
        raster_size,
        max_cameras,
        near,
        far,
        device,
        progress,
    )


def face_assignments_to_vertex_assignments(
    faces: np.ndarray,
    face_camera: np.ndarray,
    face_score: np.ndarray,
    vertex_count: int,
    face_chunk: int = DEFAULT_FACE_CHUNK,
) -> tuple[np.ndarray, np.ndarray]:
    """Select each vertex's strongest incident face in bounded face chunks."""
    face_array = np.asarray(faces)
    cameras = np.asarray(face_camera)
    scores = np.asarray(face_score)
    if face_array.ndim != 2 or face_array.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if not np.issubdtype(face_array.dtype, np.integer):
        raise ValueError("faces must contain integer indices")
    if cameras.shape != (len(face_array),) or scores.shape != (len(face_array),):
        raise ValueError("face camera and score arrays must match face count")
    if vertex_count < 0 or vertex_count > np.iinfo(np.int32).max:
        raise ValueError("vertex_count must be a nonnegative int32-compatible integer")
    if face_chunk <= 0:
        raise ValueError("face_chunk must be positive")
    if len(face_array) and (
        int(face_array.min()) < 0 or int(face_array.max()) >= vertex_count
    ):
        raise ValueError("faces contain out-of-range vertex indices")

    chunk_size = min(int(face_chunk), DEFAULT_FACE_CHUNK)
    vertex_camera = np.full(vertex_count, -1, dtype=np.int32)
    vertex_score = np.zeros(vertex_count, dtype=np.float32)
    winning_face = np.full(vertex_count, np.iinfo(np.int64).max, dtype=np.int64)

    for start in range(0, len(face_array), chunk_size):
        stop = min(start + chunk_size, len(face_array))
        chunk_scores = scores[start:stop].astype(np.float32, copy=False)
        chunk_cameras = cameras[start:stop].astype(np.int32, copy=False)
        valid_face = (
            (chunk_cameras >= 0)
            & np.isfinite(chunk_scores)
            & (chunk_scores > 0.0)
        )
        global_faces = np.arange(start, stop, dtype=np.int64)
        for corner in range(3):
            vertices = face_array[start:stop, corner]
            valid_indices = np.flatnonzero(valid_face)
            if not len(valid_indices):
                continue
            candidate_vertices = vertices[valid_indices].astype(np.int64, copy=False)
            candidate_scores = chunk_scores[valid_indices]
            candidate_faces = global_faces[valid_indices]
            order = np.lexsort(
                (candidate_faces, -candidate_scores, candidate_vertices)
            )
            ordered_vertices = candidate_vertices[order]
            first = np.empty(len(order), dtype=np.bool_)
            first[0] = True
            first[1:] = ordered_vertices[1:] != ordered_vertices[:-1]
            chosen = order[first]
            chosen_vertices = candidate_vertices[chosen]
            chosen_scores = candidate_scores[chosen]
            chosen_faces = candidate_faces[chosen]
            better = (chosen_scores > vertex_score[chosen_vertices]) | (
                (chosen_scores == vertex_score[chosen_vertices])
                & (chosen_faces < winning_face[chosen_vertices])
            )
            winners = chosen_vertices[better]
            selected = chosen[better]
            vertex_score[winners] = candidate_scores[selected]
            vertex_camera[winners] = chunk_cameras[valid_indices[selected]]
            winning_face[winners] = candidate_faces[selected]

    return vertex_camera, vertex_score


def write_binary_vertex_color_ply(
    path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    colors: np.ndarray,
    vertex_chunk: int = DEFAULT_VERTEX_CHUNK,
    face_chunk: int = DEFAULT_FACE_CHUNK,
) -> None:
    """Atomically stream a binary little-endian triangular vertex-color PLY."""
    output_path = Path(path)
    vertex_array = np.asarray(vertices)
    face_array = np.asarray(faces)
    color_array = np.asarray(colors)
    if vertex_array.dtype != np.float32 or vertex_array.ndim != 2 or vertex_array.shape[1] != 3:
        raise ValueError("vertices must be float32 with shape (V, 3)")
    if face_array.dtype != np.int32 or face_array.ndim != 2 or face_array.shape[1] != 3:
        raise ValueError("faces must be int32 with shape (F, 3)")
    if color_array.dtype != np.uint8 or color_array.shape != vertex_array.shape:
        raise ValueError("colors must be uint8 with shape (V, 3)")
    if vertex_chunk <= 0 or face_chunk <= 0:
        raise ValueError("vertex_chunk and face_chunk must be positive")
    if len(face_array) and (
        int(face_array.min()) < 0 or int(face_array.max()) >= len(vertex_array)
    ):
        raise ValueError("faces contain out-of-range vertex indices")

    vertex_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
        align=False,
    )
    face_dtype = np.dtype(
        [("count", "u1"), ("vertex_indices", "<i4", (3,))], align=False
    )
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertex_array)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {len(face_array)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as stream:
            stream.write(header)
            for start in range(0, len(vertex_array), int(vertex_chunk)):
                stop = min(start + int(vertex_chunk), len(vertex_array))
                records = np.empty(stop - start, dtype=vertex_dtype)
                records["x"] = vertex_array[start:stop, 0]
                records["y"] = vertex_array[start:stop, 1]
                records["z"] = vertex_array[start:stop, 2]
                records["red"] = color_array[start:stop, 0]
                records["green"] = color_array[start:stop, 1]
                records["blue"] = color_array[start:stop, 2]
                records.tofile(stream)
            chunk_size = min(int(face_chunk), DEFAULT_FACE_CHUNK)
            for start in range(0, len(face_array), chunk_size):
                stop = min(start + chunk_size, len(face_array))
                records = np.empty(stop - start, dtype=face_dtype)
                records["count"] = 3
                records["vertex_indices"] = face_array[start:stop]
                records.tofile(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def write_quick_preview_report(
    path: str | Path,
    report: Mapping[str, object],
) -> None:
    """Atomically write a deterministic quick-preview JSON report."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def color_vertices_from_assignments(
    vertices_world: np.ndarray,
    vertex_camera: np.ndarray,
    fallback_colors: np.ndarray,
    bundle: CameraBundle,
    vertex_chunk: int = DEFAULT_VERTEX_CHUNK,
) -> np.ndarray:
    """Sample assigned cameras in bounded chunks, preserving invalid fallbacks."""
    vertices = np.asarray(vertices_world)
    assignments = np.asarray(vertex_camera)
    fallback = np.asarray(fallback_colors)
    if vertices.dtype != np.float32 or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices_world must be float32 with shape (V, 3)")
    if assignments.shape != (len(vertices),):
        raise ValueError("vertex_camera must have one assignment per vertex")
    if fallback.dtype != np.uint8 or fallback.shape != vertices.shape:
        raise ValueError("fallback_colors must be uint8 with shape (V, 3)")
    if vertex_chunk <= 0:
        raise ValueError("vertex_chunk must be positive")

    colors = fallback.copy()
    cameras_by_id = {camera.index: camera for camera in bundle.cameras}
    selected_camera_ids = np.unique(assignments[assignments >= 0])
    unknown = [int(value) for value in selected_camera_ids if int(value) not in cameras_by_id]
    if unknown:
        raise ValueError(f"vertex assignments reference unknown cameras: {unknown}")

    for camera_id in selected_camera_ids:
        camera = cameras_by_id[int(camera_id)]
        selected_vertices = np.flatnonzero(assignments == camera_id)
        with Image.open(camera.image_path) as source:
            with source.convert("RGB") as rgb_image:
                prepared = prepare_image(np.asarray(rgb_image, dtype=np.uint8))
        for start in range(0, len(selected_vertices), int(vertex_chunk)):
            indices = selected_vertices[start : start + int(vertex_chunk)]
            uv, depth = project_world_points(
                vertices[indices], camera, bundle.world_to_chunk0
            )
            valid = (
                np.isfinite(uv).all(axis=1)
                & np.isfinite(depth)
                & (depth > 0.0)
                & (uv[:, 0] >= 0.0)
                & (uv[:, 0] <= camera.width - 1.0)
                & (uv[:, 1] >= 0.0)
                & (uv[:, 1] <= camera.height - 1.0)
            )
            if valid.any():
                sampled = bilinear_sample(prepared, uv[valid])
                colors[indices[valid]] = np.clip(
                    np.rint(sampled), 0, 255
                ).astype(np.uint8)
        del prepared, selected_vertices
    return colors
