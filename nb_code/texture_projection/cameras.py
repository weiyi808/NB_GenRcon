"""Load cameras and project world points through chunk-0 coordinates."""

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from PIL import Image

from .types import Camera, CameraBundle, finite_matrix


def filter_camera_bundle(
    bundle: CameraBundle,
    requested_indices: Sequence[int] | None,
) -> CameraBundle:
    """Return an immutable bundle containing exactly the requested cameras."""
    if requested_indices is None:
        return bundle
    indices = tuple(requested_indices)
    if not indices:
        raise ValueError("camera indices must not be empty")
    if any(
        isinstance(index, (bool, np.bool_))
        or not isinstance(index, (int, np.integer))
        or index < 0
        for index in indices
    ):
        raise ValueError("camera indices must be nonnegative integers")
    normalized = tuple(int(index) for index in indices)
    if len(set(normalized)) != len(normalized):
        raise ValueError("camera indices must be unique")

    requested = set(normalized)
    selected = tuple(
        camera
        for camera in sorted(bundle.cameras, key=lambda item: item.index)
        if camera.index in requested
    )
    missing = sorted(requested - {camera.index for camera in selected})
    if missing:
        raise ValueError(f"camera indices not present in bundle: {missing}")
    return CameraBundle(selected, bundle.world_to_chunk0)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def load_camera_bundle(
    camera_json: str | Path,
    transform_json: str | Path,
) -> CameraBundle:
    """Load scene cameras and the original-world to chunk-0 transform."""
    camera_path = Path(camera_json)
    transform_path = Path(transform_json)
    camera_data = _read_json(camera_path)
    transform_data = _read_json(transform_path)

    scene = camera_data.get("scene")
    if not isinstance(scene, list) or not scene:
        raise ValueError("camera JSON scene must be a nonempty list")

    chunks = transform_data.get("chunks")
    if not isinstance(chunks, list):
        raise ValueError("transform JSON chunks must be a list")
    chunk0 = next(
        (chunk for chunk in chunks if isinstance(chunk, dict) and chunk.get("index") == 0),
        None,
    )
    if chunk0 is None:
        raise ValueError("transform JSON does not contain chunk index 0")
    world_to_chunk0 = finite_matrix(
        chunk0.get("M_original_to_chunk"),
        (4, 4),
        "M_original_to_chunk for chunk 0",
    )

    cameras = []
    for index, entry in enumerate(scene):
        if not isinstance(entry, dict):
            raise ValueError(f"camera scene entry {index} must be an object")
        raw_image_path = entry.get("img_path")
        if not isinstance(raw_image_path, str) or not raw_image_path:
            raise ValueError(f"camera scene entry {index} has an invalid img_path")
        image_path = Path(raw_image_path)
        if not image_path.is_absolute():
            image_path = camera_path.parent / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"camera image not found: {image_path}")

        try:
            with Image.open(image_path) as image:
                image.load()
                width, height = image.size
        except OSError as exc:
            raise OSError(f"failed to decode camera image {image_path}: {exc}") from exc
        cameras.append(
            Camera(
                index=index,
                image_path=image_path,
                intrinsics_norm=finite_matrix(
                    entry.get("intrinsics"),
                    (3, 3),
                    f"camera {index} intrinsics",
                ),
                extrinsics_c0=finite_matrix(
                    entry.get("extrinsics_c0"),
                    (4, 4),
                    f"camera {index} extrinsics_c0",
                ),
                width=width,
                height=height,
            )
        )

    return CameraBundle(cameras=tuple(cameras), world_to_chunk0=world_to_chunk0)


def project_world_points(
    points_world: ArrayLike,
    camera: Camera,
    world_to_chunk0: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Project Nx3 original-world points and return pixel coordinates and depth."""
    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points_world must have shape (N, 3), got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("points_world must contain only finite values")
    world_to_chunk = finite_matrix(world_to_chunk0, (4, 4), "world_to_chunk0")

    homogeneous = np.concatenate(
        [points, np.ones((points.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    points_camera = (camera.extrinsics_c0 @ world_to_chunk @ homogeneous.T).T
    xyz_camera = points_camera[:, :3]
    depth = xyz_camera[:, 2].copy()

    pixel_scale = np.diag([camera.width, camera.height, 1.0])
    intrinsics_pixels = pixel_scale @ camera.intrinsics_norm
    projected = (intrinsics_pixels @ xyz_camera.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = projected[:, :2] / projected[:, 2:3]
    return uv, depth
