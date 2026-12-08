"""Stable loading of GLB geometry and PBR base-color data."""

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial

from .types import GeometryPart, LoadedScene


def _validate_faces(
    faces: np.ndarray,
    vertex_count: int,
    geometry_name: str,
) -> None:
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(
            f"geometry {geometry_name!r} must contain nonempty triangular faces"
        )
    if np.any(faces < 0):
        raise ValueError(f"geometry {geometry_name!r} has negative face indices")
    if int(faces.max()) >= vertex_count:
        raise ValueError(
            f"geometry {geometry_name!r} face index exceeds vertex count "
            f"{vertex_count}"
        )


def _transform_normals(normals: np.ndarray, transform: np.ndarray) -> np.ndarray:
    try:
        normal_matrix = np.linalg.inv(transform[:3, :3])
    except np.linalg.LinAlgError as exc:
        raise ValueError("geometry transform is singular") from exc
    transformed = normals @ normal_matrix
    lengths = np.linalg.norm(transformed, axis=1)
    if np.any(lengths == 0.0):
        raise ValueError("geometry contains zero-length vertex normals")
    transformed /= lengths[:, None]
    return transformed


def _repair_zero_vertex_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
) -> np.ndarray:
    """Replace rare zero normals with the largest usable incident face normal."""
    repaired = np.array(normals, dtype=np.float64, copy=True)
    lengths = np.linalg.norm(repaired, axis=1)
    zero_vertices = np.flatnonzero(lengths <= np.finfo(np.float64).eps)
    if not len(zero_vertices):
        repaired.setflags(write=False)
        return repaired

    for vertex_id in zero_vertices:
        incident = np.flatnonzero(np.any(faces == vertex_id, axis=1))
        triangles = vertices[faces[incident]]
        face_vectors = np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        )
        face_lengths = np.linalg.norm(face_vectors, axis=1)
        usable = np.flatnonzero(face_lengths > np.finfo(np.float64).eps)
        if len(usable):
            local_face_id = usable[np.argmax(face_lengths[usable])]
            repaired[vertex_id] = (
                face_vectors[local_face_id] / face_lengths[local_face_id]
            )
        else:
            repaired[vertex_id] = [0.0, 0.0, 1.0]
    repaired.setflags(write=False)
    return repaired


def _base_color_image(material: PBRMaterial) -> Image.Image:
    texture = material.baseColorTexture
    if texture is not None:
        if isinstance(texture, Image.Image):
            return texture.convert("RGBA")
        return Image.fromarray(np.asarray(texture)).convert("RGBA")

    factor = material.baseColorFactor
    rgba = np.array([255, 255, 255, 255], dtype=np.uint8)
    if factor is not None:
        rgba = trimesh.visual.color.to_rgba(factor)
    return Image.new("RGBA", (1, 1), tuple(int(channel) for channel in rgba))


def load_glb_scene(path: str | Path) -> LoadedScene:
    """Load a GLB into validated, deterministic geometry partitions."""
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    scene = trimesh.load(source_path, force="scene", process=False)
    if not isinstance(scene, trimesh.Scene):
        raise ValueError(f"failed to load {source_path} as a trimesh scene")

    parts: list[GeometryPart] = []
    geometry_cache: dict[
        str,
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            PBRMaterial,
            Image.Image,
        ],
    ] = {}
    vertex_offset = 0
    face_offset = 0
    for node_name in scene.graph.nodes_geometry:
        transform_value, geometry_name = scene.graph[node_name]
        geometry = scene.geometry[geometry_name]
        cached = geometry_cache.get(geometry_name)
        if cached is None:
            vertices = np.asarray(geometry.vertices, dtype=np.float64)
            if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
                raise ValueError(
                    f"geometry {geometry_name!r} must contain vertices with shape (V, 3)"
                )

            source_faces = np.asarray(geometry.faces, dtype=np.int64)
            _validate_faces(source_faces, len(vertices), geometry_name)
            faces = np.array(source_faces, dtype=np.int64, copy=True)
            faces.setflags(write=False)

            uv_value = getattr(geometry.visual, "uv", None)
            if uv_value is None:
                raise ValueError(
                    f"geometry {geometry_name!r} requires per-vertex UV coordinates"
                )
            source_uv = np.asarray(uv_value, dtype=np.float64)
            if source_uv.shape != (len(vertices), 2):
                raise ValueError(
                    f"geometry {geometry_name!r} requires per-vertex UV shape "
                    f"({len(vertices)}, 2), got {source_uv.shape}"
                )
            uv = np.array(source_uv, dtype=np.float64, copy=True)
            uv.setflags(write=False)

            normals = np.asarray(geometry.vertex_normals, dtype=np.float64)
            if normals.shape != vertices.shape:
                raise ValueError(
                    f"geometry {geometry_name!r} has invalid vertex normals"
                )
            normals = _repair_zero_vertex_normals(vertices, faces, normals)

            material = getattr(geometry.visual, "material", None)
            if not isinstance(material, PBRMaterial):
                raise ValueError(
                    f"geometry {geometry_name!r} requires a PBR-compatible material"
                )
            base_color = _base_color_image(material)
            cached = (vertices, faces, normals, uv, material, base_color)
            geometry_cache[geometry_name] = cached
        vertices, faces, normals, uv, material, base_color = cached

        transform = np.asarray(transform_value, dtype=np.float64)
        vertices_world = trimesh.transform_points(vertices, transform)
        normals_world = _transform_normals(normals, transform)
        vertices_world.setflags(write=False)
        normals_world.setflags(write=False)
        part = GeometryPart(
            name=geometry_name,
            vertices_world=vertices_world,
            faces=faces,
            normals_world=normals_world,
            uv=uv,
            material=material,
            base_color=base_color,
            vertex_offset=vertex_offset,
            face_offset=face_offset,
        )
        parts.append(part)
        vertex_offset += part.vertex_count
        face_offset += part.face_count

    if not parts:
        raise ValueError(f"scene {source_path} contains no usable geometry")

    return LoadedScene(
        source_path=source_path,
        trimesh_scene=scene,
        parts=tuple(parts),
        vertex_count=vertex_offset,
        face_count=face_offset,
    )
