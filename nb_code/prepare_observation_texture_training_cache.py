"""Build sparse observation-texture training caches from GenRecon outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from nb_code.texture_projection.cameras import (
        load_camera_bundle,
        project_world_points,
    )
    from nb_code.texture_projection.color import (
        bilinear_sample,
        border_confidence,
        laplacian_sharpness_map,
    )
except ModuleNotFoundError:
    from texture_projection.cameras import load_camera_bundle, project_world_points
    from texture_projection.color import (
        bilinear_sample,
        border_confidence,
        laplacian_sharpness_map,
    )

from genrecon.observation_texture.cache import (
    ObservationTextureSample,
    build_six_neighbor_edges,
    save_observation_texture_sample,
    sha256_file,
)


PART_PATTERN = re.compile(r"^chunk_(\d{3})$")


def normalized_voxel_centers(
    coords: torch.Tensor,
    *,
    origin: torch.Tensor,
    voxel_size: float,
) -> torch.Tensor:
    if not isinstance(coords, torch.Tensor) or coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords must have shape (P, 3)")
    if not isinstance(origin, torch.Tensor) or origin.shape != (3,):
        raise ValueError("origin must have shape (3,)")
    resolved_size = float(voxel_size)
    if not np.isfinite(resolved_size) or resolved_size <= 0.0:
        raise ValueError("voxel_size must be positive and finite")
    return origin.to(dtype=torch.float32) + (
        coords.to(dtype=torch.float32) + 0.5
    ) * resolved_size


def deterministic_view_split(
    camera_ids: np.ndarray | Sequence[int], *, target_stride: int
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.asarray(camera_ids)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("camera_ids must be a 1D integer array")
    ordered = np.array(sorted(set(int(value) for value in ids)), dtype=np.int32)
    if ordered.size < 2:
        raise ValueError("at least two cameras are required")
    if isinstance(target_stride, bool) or int(target_stride) < 2:
        raise ValueError("target_stride must be an integer >= 2")
    positions = np.arange(ordered.size)
    target_mask = positions % int(target_stride) == 0
    if bool(target_mask.all()):
        target_mask[-1] = False
    return ordered[~target_mask], ordered[target_mask]


def visibility_reliability(
    *,
    projected_depth: torch.Tensor,
    rendered_depth: torch.Tensor,
    border: torch.Tensor,
    sharpness: torch.Tensor,
    tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = (projected_depth, rendered_depth, border, sharpness)
    if any(not isinstance(value, torch.Tensor) or value.ndim != 1 for value in tensors):
        raise ValueError("depth, border, and sharpness inputs must be 1D tensors")
    if len({tuple(value.shape) for value in tensors}) != 1:
        raise ValueError("depth, border, and sharpness inputs must share shape")
    resolved_tolerance = float(tolerance)
    if not np.isfinite(resolved_tolerance) or resolved_tolerance <= 0.0:
        raise ValueError("tolerance must be positive and finite")
    finite = torch.stack([torch.isfinite(value) for value in tensors]).all(dim=0)
    difference = torch.abs(projected_depth - rendered_depth)
    mask = (
        finite
        & (projected_depth > 0.0)
        & (rendered_depth > 0.0)
        & (difference <= resolved_tolerance)
    )
    agreement = torch.clamp(1.0 - difference / resolved_tolerance, 0.0, 1.0)
    channels = torch.stack(
        (
            agreement,
            border.clamp(0.0, 1.0),
            sharpness.clamp(0.0, 1.0),
            torch.ones_like(agreement),
        ),
        dim=-1,
    )
    channels = channels * mask[:, None].to(channels.dtype)
    return channels.to(dtype=torch.float32), mask


def _scene_file(scene_dir: Path, name: str) -> Path:
    root = scene_dir.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.exists():
        raise FileNotFoundError(f"required scene file not found: {path}")
    if not path.is_file():
        raise ValueError(f"scene input must be a regular file: {path}")
    return path


def _part_index(part_name: str) -> int:
    match = PART_PATTERN.fullmatch(part_name)
    if match is None:
        raise ValueError("part_name must match chunk_NNN")
    return int(match.group(1))


def _load_scene_inputs(scene_dir: Path) -> tuple[dict, dict]:
    glb_input_path = _scene_file(scene_dir, "to_glb_inputs.pt")
    chunk_input_path = _scene_file(scene_dir, "chunk_inputs.pt")
    glb_inputs = torch.load(glb_input_path, map_location="cpu", weights_only=False)
    chunk_inputs = torch.load(
        chunk_input_path, map_location="cpu", weights_only=False
    )
    if not isinstance(glb_inputs, dict) or not isinstance(chunk_inputs, dict):
        raise ValueError("scene tensor inputs must contain dictionaries")
    return glb_inputs, chunk_inputs


def _select_chunk_points(
    glb_inputs: dict,
    chunk_inputs: dict,
    part_index: int,
    max_points: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    required = {"coords", "attr_volume", "attr_layout", "aabb", "voxel_size"}
    if not required.issubset(glb_inputs):
        raise ValueError(f"to_glb_inputs.pt is missing {sorted(required - set(glb_inputs))}")
    chunk_indices = [int(value) for value in chunk_inputs["chunk_indices"]]
    if part_index not in chunk_indices:
        raise ValueError(f"chunk_{part_index:03d} is absent from chunk_inputs.pt")
    position = chunk_indices.index(part_index)
    centers = torch.as_tensor(chunk_inputs["chunk_centers_world"], dtype=torch.float32)
    center = centers[position]
    chunk_size = float(chunk_inputs["chunk_size_world"])

    coords = torch.as_tensor(glb_inputs["coords"], dtype=torch.int32)
    origin = torch.as_tensor(glb_inputs["aabb"][0], dtype=torch.float32)
    points = normalized_voxel_centers(
        coords, origin=origin, voxel_size=float(glb_inputs["voxel_size"])
    )
    half = chunk_size * 0.5 + float(glb_inputs["voxel_size"])
    selected = torch.all(torch.abs(points - center) <= half, dim=1)
    indices = torch.nonzero(selected, as_tuple=False).flatten()
    if indices.numel() == 0:
        raise ValueError(f"chunk_{part_index:03d} contains zero decoded voxels")

    selected_coords = coords[indices]
    order_np = np.lexsort(
        (
            selected_coords[:, 2].numpy(),
            selected_coords[:, 1].numpy(),
            selected_coords[:, 0].numpy(),
        )
    )
    order = torch.from_numpy(order_np.copy()).long()
    indices = indices[order]
    if indices.numel() > max_points:
        generator = torch.Generator().manual_seed(42 + part_index)
        keep = torch.randperm(indices.numel(), generator=generator)[:max_points]
        keep = torch.sort(keep).values
        indices = indices[keep]

    layout = glb_inputs["attr_layout"]
    if "base_color" not in layout:
        raise ValueError("attr_layout does not contain base_color")
    attrs = torch.as_tensor(glb_inputs["attr_volume"], dtype=torch.float32)
    generated_rgb = attrs[indices, layout["base_color"]]
    if generated_rgb.shape[1] != 3:
        raise ValueError("base_color layout must contain exactly three channels")
    return coords[indices], points[indices], generated_rgb.clamp(0.0, 1.0)


def _choose_condition_ids(ids: np.ndarray, maximum: int) -> np.ndarray:
    if ids.size <= maximum:
        return ids
    positions = np.linspace(0, ids.size - 1, maximum).round().astype(np.int64)
    return ids[np.unique(positions)]


def _sample_normalized_rgb(
    image: np.ndarray, uv: np.ndarray
) -> np.ndarray:
    """Sample normalized RGB while removing interpolation roundoff overflow."""
    return np.clip(bilinear_sample(image, uv), 0.0, 1.0).astype(
        np.float32, copy=False
    )


def _sample_camera(
    *,
    camera,
    bundle,
    points_world: np.ndarray,
    mesh,
    renderer,
    visibility_size: int,
    depth_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    transform = camera.extrinsics_c0 @ bundle.world_to_chunk0
    transform_t = torch.as_tensor(transform, dtype=torch.float32, device=mesh.device)
    vertices_h = torch.cat(
        (mesh.vertices, torch.ones_like(mesh.vertices[:, :1])), dim=1
    )
    camera_depth = (vertices_h @ transform_t.T)[:, 2]
    positive = camera_depth[torch.isfinite(camera_depth) & (camera_depth > 0)]
    if positive.numel() == 0:
        point_count = points_world.shape[0]
        return (
            np.zeros((point_count, 3), dtype=np.float32),
            np.zeros((point_count, 4), dtype=np.float32),
            np.zeros(point_count, dtype=bool),
        )
    renderer.rendering_options.near = max(float(positive.min()) * 0.5, 1e-3)
    renderer.rendering_options.far = max(
        float(positive.max()) * 2.0, renderer.rendering_options.near + 1.0
    )
    rendered = renderer.render(
        mesh,
        transform_t,
        torch.tensor(
            np.array(camera.intrinsics_norm, copy=True),
            dtype=torch.float32,
            device=mesh.device,
        ),
        return_types=["depth"],
    )["depth"]
    depth_image = rendered.detach().float().cpu().numpy()

    uv, projected_depth = project_world_points(
        points_world, camera, bundle.world_to_chunk0
    )
    valid_uv = (
        np.isfinite(uv).all(axis=1)
        & np.isfinite(projected_depth)
        & (projected_depth > 0.0)
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] <= camera.width - 1.0)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] <= camera.height - 1.0)
    )
    render_uv = np.empty_like(uv)
    render_uv[:, 0] = uv[:, 0] / max(camera.width - 1, 1) * (visibility_size - 1)
    render_uv[:, 1] = uv[:, 1] / max(camera.height - 1, 1) * (visibility_size - 1)
    sampled_depth = bilinear_sample(depth_image, render_uv)

    with Image.open(camera.image_path) as source:
        source.load()
        rgb = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        alpha = None
        if "A" in source.getbands():
            alpha = np.asarray(source.getchannel("A"), dtype=np.float32) / 255.0
    sampled_rgb = _sample_normalized_rgb(rgb, uv)
    sharpness_map = laplacian_sharpness_map(rgb)
    sharp_scale = max(float(np.percentile(sharpness_map, 90.0)), 1e-6)
    sampled_sharpness = np.clip(
        bilinear_sample(sharpness_map, uv) / sharp_scale, 0.0, 1.0
    )
    sampled_border = border_confidence(
        uv, camera.width, camera.height, margin_fraction=0.05
    )
    reliability, mask = visibility_reliability(
        projected_depth=torch.from_numpy(projected_depth.astype(np.float32)),
        rendered_depth=torch.from_numpy(sampled_depth.astype(np.float32)),
        border=torch.from_numpy(sampled_border),
        sharpness=torch.from_numpy(sampled_sharpness),
        tolerance=depth_tolerance,
    )
    final_mask = mask.numpy() & valid_uv
    if alpha is not None:
        final_mask &= bilinear_sample(alpha, uv) >= 0.5
    reliability_np = reliability.numpy()
    reliability_np[~final_mask] = 0.0
    sampled_rgb[~final_mask] = 0.0
    return sampled_rgb.astype(np.float32), reliability_np, final_mask


def _weighted_target(
    colors: np.ndarray, reliability: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    point_count = colors.shape[0]
    target = np.zeros((point_count, 3), dtype=np.float32)
    target_mask = mask.any(axis=1)
    luminance = colors @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    scalar = reliability.prod(axis=-1) * mask
    for point in np.flatnonzero(target_mask):
        valid = np.flatnonzero(mask[point])
        order = valid[np.argsort(luminance[point, valid], kind="stable")]
        weights = scalar[point, order]
        if float(weights.sum()) <= 0.0:
            chosen = order[len(order) // 2]
        else:
            chosen = order[
                int(np.searchsorted(np.cumsum(weights), 0.5 * weights.sum()))
            ]
        target[point] = colors[point, chosen]
    return target, target_mask


def _resolve_camera_image_paths(
    cameras_by_id: dict[int, object],
    camera_ids: Sequence[int],
    image_root: Path,
) -> list[Path]:
    root = image_root.resolve()
    paths: list[Path] = []
    for camera_id in camera_ids:
        camera = cameras_by_id[int(camera_id)]
        path = Path(camera.image_path).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"camera image is outside image root: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"camera image not found: {path}")
        paths.append(path)
    return sorted(set(paths))


def _digest_files(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for source in sorted(Path(path).resolve() for path in paths):
        encoded_path = str(source).encode()
        digest.update(len(encoded_path).to_bytes(8, "big"))
        digest.update(encoded_path)
        digest.update(source.stat().st_size.to_bytes(8, "big"))
        with source.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def _require_stable_digest(
    paths: Sequence[Path], expected: str, label: str
) -> None:
    if _digest_files(paths) != expected:
        raise RuntimeError(f"{label} changed during cache construction")


def _write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_cache(arguments: argparse.Namespace) -> Path:
    scene_dir = Path(arguments.scene_dir).resolve()
    image_root = Path(arguments.image_root).resolve()
    output_dir = Path(arguments.output_dir).resolve()
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"scene directory not found: {scene_dir}")
    if not image_root.is_dir():
        raise FileNotFoundError(f"image root not found: {image_root}")
    scene_input_paths = [
        _scene_file(scene_dir, "to_glb_inputs.pt"),
        _scene_file(scene_dir, "chunk_inputs.pt"),
        _scene_file(scene_dir, "cameras.json"),
        _scene_file(scene_dir, "chunk_transforms.json"),
    ]
    scene_digest_before_load = _digest_files(scene_input_paths)
    part_index = _part_index(arguments.part_name)
    glb_inputs, chunk_inputs = _load_scene_inputs(scene_dir)
    coords, points, generated_rgb = _select_chunk_points(
        glb_inputs, chunk_inputs, part_index, arguments.max_points
    )
    bundle = load_camera_bundle(
        _scene_file(scene_dir, "cameras.json"),
        _scene_file(scene_dir, "chunk_transforms.json"),
    )
    all_ids = np.array([camera.index for camera in bundle.cameras], dtype=np.int32)
    condition_ids, target_ids = deterministic_view_split(
        all_ids, target_stride=arguments.target_stride
    )
    condition_ids = _choose_condition_ids(
        condition_ids, arguments.max_condition_views
    )
    cameras_by_id = {camera.index: camera for camera in bundle.cameras}
    camera_image_paths = _resolve_camera_image_paths(
        cameras_by_id,
        np.concatenate((condition_ids, target_ids)).tolist(),
        image_root,
    )
    input_paths = [*scene_input_paths, *camera_image_paths]
    input_digest = _digest_files(input_paths)
    _require_stable_digest(
        scene_input_paths, scene_digest_before_load, "scene inputs"
    )

    from genrecon.renderers import MeshRenderer
    from genrecon.representations import Mesh

    device = torch.device(arguments.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("cache construction requires an available CUDA device")
    mesh = Mesh(
        torch.as_tensor(glb_inputs["vertices"], device=device),
        torch.as_tensor(glb_inputs["faces"], device=device),
    )
    renderer = MeshRenderer(
        {
            "resolution": arguments.visibility_size,
            "near": 0.01,
            "far": 1000.0,
            "ssaa": 1,
            "antialias": False,
        },
        device=str(device),
    )
    points_np = points.numpy().astype(np.float64, copy=False)

    condition_colors = []
    condition_reliability = []
    condition_masks = []
    for camera_id in condition_ids:
        color, reliability, mask = _sample_camera(
            camera=cameras_by_id[int(camera_id)],
            bundle=bundle,
            points_world=points_np,
            mesh=mesh,
            renderer=renderer,
            visibility_size=arguments.visibility_size,
            depth_tolerance=arguments.depth_tolerance,
        )
        condition_colors.append(color)
        condition_reliability.append(reliability)
        condition_masks.append(mask)

    target_colors = []
    target_reliability = []
    target_masks = []
    for camera_id in target_ids:
        color, reliability, mask = _sample_camera(
            camera=cameras_by_id[int(camera_id)],
            bundle=bundle,
            points_world=points_np,
            mesh=mesh,
            renderer=renderer,
            visibility_size=arguments.visibility_size,
            depth_tolerance=arguments.depth_tolerance,
        )
        target_colors.append(color)
        target_reliability.append(reliability)
        target_masks.append(mask)

    observed_rgb = np.stack(condition_colors, axis=1)
    reliability = np.stack(condition_reliability, axis=1)
    observation_mask = np.stack(condition_masks, axis=1)
    target_rgb, target_mask = _weighted_target(
        np.stack(target_colors, axis=1),
        np.stack(target_reliability, axis=1),
        np.stack(target_masks, axis=1),
    )
    sample = ObservationTextureSample(
        coords=coords.to(dtype=torch.int32).contiguous(),
        generated_rgb=generated_rgb.to(dtype=torch.float32).contiguous(),
        observed_rgb=torch.from_numpy(observed_rgb).contiguous(),
        reliability=torch.from_numpy(reliability).contiguous(),
        observation_mask=torch.from_numpy(observation_mask).contiguous(),
        target_rgb=torch.from_numpy(target_rgb).contiguous(),
        target_mask=torch.from_numpy(target_mask).contiguous(),
        edges=build_six_neighbor_edges(coords),
        camera_ids=torch.from_numpy(condition_ids.copy()),
    )
    sample.validate()
    _require_stable_digest(input_paths, input_digest, "cache inputs")
    output_path = output_dir / f"{arguments.part_name}.pt"
    save_observation_texture_sample(output_path, sample)
    cache_digest = sha256_file(output_path)
    metadata = {
        "schema_version": 2,
        "part_name": arguments.part_name,
        "scene_dir": str(scene_dir),
        "image_root": str(image_root),
        "input_digest": input_digest,
        "cache_digest": cache_digest,
        "point_count": int(coords.shape[0]),
        "edge_count": int(sample.edges.shape[0]),
        "observed_point_count": int(sample.observation_mask.any(dim=1).sum()),
        "target_point_count": int(sample.target_mask.sum()),
        "condition_camera_ids": condition_ids.tolist(),
        "target_camera_ids": target_ids.tolist(),
        "source_image_count": len(camera_image_paths),
        "visibility_size": arguments.visibility_size,
        "depth_tolerance": arguments.depth_tolerance,
        "max_points": arguments.max_points,
    }
    metadata_path = output_dir / f"{arguments.part_name}.metadata.json"
    _write_json_atomic(metadata_path, metadata)
    metadata_index = {
        "schema_version": 1,
        "samples": {
            path.name.removesuffix(".metadata.json"): path.name
            for path in sorted(output_dir.glob("chunk_*.metadata.json"))
        },
    }
    _write_json_atomic(output_dir / "metadata.json", metadata_index)
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--part-name", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--visibility-size", type=int, default=512)
    parser.add_argument("--max-condition-views", type=int, default=8)
    parser.add_argument("--target-stride", type=int, default=5)
    parser.add_argument("--depth-tolerance", type=float, default=0.02)
    parser.add_argument("--max-points", type=int, default=250_000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    for name in ("visibility_size", "max_condition_views", "max_points"):
        if getattr(arguments, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if arguments.target_stride < 2:
        parser.error("--target-stride must be at least 2")
    if not np.isfinite(arguments.depth_tolerance) or arguments.depth_tolerance <= 0:
        parser.error("--depth-tolerance must be positive and finite")
    path = build_cache(arguments)
    print(f"observation texture cache written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
