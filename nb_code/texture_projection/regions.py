"""Deterministic continuous face regions and region camera assignments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse import csgraph

from .types import CameraBundle


def _owned_readonly(value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


@dataclass(frozen=True, eq=False)
class FaceRegions:
    face_region: NDArray[np.int32]
    face_area: NDArray[np.float64]
    region_face_count: NDArray[np.int64]
    region_area: NDArray[np.float64]
    face_adjacency: sparse.csr_matrix | None = None
    boundary_face: NDArray[np.bool_] | None = None

    @property
    def region_count(self) -> int:
        return len(self.region_face_count)


@dataclass(frozen=True, eq=False)
class RegionSelection:
    region_camera: NDArray[np.int32]
    region_coverage: NDArray[np.float64]
    region_quality: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class RegionAssignmentRegularization:
    face_camera: NDArray[np.int32]
    face_score: NDArray[np.float32]
    face_change: NDArray[np.int8]
    removed_component_count: int
    removed_face_count: int
    removed_area: float
    filled_component_count: int
    filled_face_count: int
    filled_area: float
    transition_edges_before: int
    transition_edges_after: int
    adjacency_edge_count: int
    assigned_face_count_before: int
    assigned_face_count_after: int


def _validate_component_ratio(name: str, value: object) -> float:
    try:
        ratio = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} ratio must be finite and in [0, 1]") from exc
    if not np.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError(f"{name} ratio must be finite and in [0, 1]")
    return ratio


def regularize_region_assignments(
    regions: FaceRegions,
    selection: RegionSelection,
    face_camera: NDArray[np.int32],
    face_score: NDArray[np.float32],
    *,
    min_projected_component_area_ratio: float,
    max_fallback_hole_area_ratio: float,
) -> RegionAssignmentRegularization:
    """Regularize small projected islands and enclosed fallback holes."""
    minimum_projected = _validate_component_ratio(
        "minimum projected component area", min_projected_component_area_ratio
    )
    maximum_hole = _validate_component_ratio(
        "maximum fallback hole area", max_fallback_hole_area_ratio
    )
    face_count = len(regions.face_region)
    if (
        not isinstance(face_camera, np.ndarray)
        or face_camera.dtype != np.int32
        or face_camera.shape != (face_count,)
    ):
        raise ValueError("face_camera must be int32 and match region faces")
    if (
        not isinstance(face_score, np.ndarray)
        or face_score.dtype != np.float32
        or face_score.shape != (face_count,)
    ):
        raise ValueError("face_score must be float32 and match region faces")
    if not np.isfinite(face_score).all() or np.any(face_score < 0.0):
        raise ValueError("face_score must be finite and nonnegative")
    projected = face_camera >= 0
    if np.any(face_camera < -1):
        raise ValueError("face_camera contains invalid camera IDs below -1")
    if np.any(projected != (face_score > 0.0)):
        raise ValueError("face camera and score assignment states must match")
    if (
        selection.region_camera.shape != (regions.region_count,)
        or selection.region_quality.shape != (regions.region_count,)
    ):
        raise ValueError("region selection must match region count")
    if not np.isfinite(selection.region_quality).all() or np.any(
        selection.region_quality < 0.0
    ):
        raise ValueError("region quality must be finite and nonnegative")
    if face_count and np.any(
        projected
        & (
            face_camera
            != selection.region_camera[regions.face_region]
        )
    ):
        raise ValueError("assigned faces must use their selected region camera")

    adjacency = regions.face_adjacency
    boundary_face = regions.boundary_face
    if minimum_projected > 0.0 or maximum_hole > 0.0:
        if (
            adjacency is None
            or boundary_face is None
            or not sparse.isspmatrix_csr(adjacency)
            or adjacency.shape != (face_count, face_count)
            or boundary_face.dtype != np.dtype(bool)
            or boundary_face.shape != (face_count,)
        ):
            raise ValueError("region topology is required for regularization")

    if minimum_projected == 0.0 and maximum_hole == 0.0:
        return RegionAssignmentRegularization(
            face_camera=_owned_readonly(face_camera, np.dtype(np.int32)),
            face_score=_owned_readonly(face_score, np.dtype(np.float32)),
            face_change=_owned_readonly(
                np.zeros(face_count, dtype=np.int8), np.dtype(np.int8)
            ),
            removed_component_count=0,
            removed_face_count=0,
            removed_area=0.0,
            filled_component_count=0,
            filled_face_count=0,
            filled_area=0.0,
            transition_edges_before=0,
            transition_edges_after=0,
            adjacency_edge_count=0,
            assigned_face_count_before=int(np.count_nonzero(projected)),
            assigned_face_count_after=int(np.count_nonzero(projected)),
        )

    upper = sparse.triu(adjacency, k=1, format="coo")
    left = upper.row.astype(np.int32, copy=False)
    right = upper.col.astype(np.int32, copy=False)
    if np.any(regions.face_region[left] != regions.face_region[right]):
        raise ValueError("face adjacency contains cross region edges")
    same_state = projected[left] == projected[right]
    component_left = left[same_state]
    component_right = right[same_state]
    rows = np.concatenate((component_left, component_right))
    columns = np.concatenate((component_right, component_left))
    component_graph = sparse.coo_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, columns)),
        shape=(face_count, face_count),
    ).tocsr()
    component_count, labels = csgraph.connected_components(
        component_graph, directed=False, return_labels=True
    )
    labels = labels.astype(np.int32, copy=False)
    component_area = np.bincount(
        labels, weights=regions.face_area, minlength=component_count
    )
    component_face_count = np.bincount(
        labels, minlength=component_count
    ).astype(np.int64, copy=False)
    minimum_face = np.full(component_count, face_count, dtype=np.int64)
    np.minimum.at(minimum_face, labels, np.arange(face_count, dtype=np.int64))
    component_region = regions.face_region[minimum_face]
    component_projected = projected[minimum_face]
    component_boundary = np.zeros(component_count, dtype=bool)
    np.logical_or.at(component_boundary, labels, boundary_face)
    component_ratio = np.divide(
        component_area,
        regions.region_area[component_region],
        out=np.zeros_like(component_area),
        where=regions.region_area[component_region] > 0.0,
    )

    remove_component = (
        component_projected
        & (component_area > 0.0)
        & (component_ratio < minimum_projected)
    )
    fill_component = (
        ~component_projected
        & (component_area > 0.0)
        & (component_ratio < maximum_hole)
        & ~component_boundary
        & (selection.region_camera[component_region] >= 0)
        & (selection.region_quality[component_region] > 0.0)
    )
    remove_face = remove_component[labels]
    fill_face = fill_component[labels]

    output_camera = np.array(face_camera, copy=True, order="C")
    output_score = np.array(face_score, copy=True, order="C")
    face_change = np.zeros(face_count, dtype=np.int8)
    output_camera[remove_face] = -1
    output_score[remove_face] = 0.0
    face_change[remove_face] = -1
    fill_regions = regions.face_region[fill_face]
    output_camera[fill_face] = selection.region_camera[fill_regions]
    output_score[fill_face] = selection.region_quality[fill_regions].astype(
        np.float32
    )
    face_change[fill_face] = 1

    projected_after = output_camera >= 0
    transition_before = int(
        np.count_nonzero(projected[left] != projected[right])
    )
    transition_after = int(
        np.count_nonzero(projected_after[left] != projected_after[right])
    )
    return RegionAssignmentRegularization(
        face_camera=_owned_readonly(output_camera, np.dtype(np.int32)),
        face_score=_owned_readonly(output_score, np.dtype(np.float32)),
        face_change=_owned_readonly(face_change, np.dtype(np.int8)),
        removed_component_count=int(np.count_nonzero(remove_component)),
        removed_face_count=int(component_face_count[remove_component].sum()),
        removed_area=float(component_area[remove_component].sum()),
        filled_component_count=int(np.count_nonzero(fill_component)),
        filled_face_count=int(component_face_count[fill_component].sum()),
        filled_area=float(component_area[fill_component].sum()),
        transition_edges_before=transition_before,
        transition_edges_after=transition_after,
        adjacency_edge_count=len(left),
        assigned_face_count_before=int(np.count_nonzero(projected)),
        assigned_face_count_after=int(np.count_nonzero(projected_after)),
    )


def _validate_observation_arrays(
    visible_face_ids: np.ndarray,
    face_scores: np.ndarray,
    face_count: int,
) -> None:
    if (
        not isinstance(visible_face_ids, np.ndarray)
        or visible_face_ids.dtype != np.int32
        or visible_face_ids.ndim != 1
    ):
        raise ValueError("visible_face_ids must be a 1D int32 array")
    if (
        not isinstance(face_scores, np.ndarray)
        or face_scores.dtype != np.float32
        or face_scores.shape != visible_face_ids.shape
    ):
        raise ValueError("face_scores must be float32 and match visible_face_ids")
    if len(visible_face_ids):
        if int(visible_face_ids.min()) < 0 or int(visible_face_ids.max()) >= face_count:
            raise ValueError("visible face ids are out of range")
        if len(np.unique(visible_face_ids)) != len(visible_face_ids):
            raise ValueError("visible face ids must be unique")
    if not np.isfinite(face_scores).all() or np.any(face_scores < 0.0):
        raise ValueError("face scores must be finite and nonnegative")


class RegionCameraSelector:
    """Retain only the best eligible camera for each region."""

    def __init__(self, regions: FaceRegions, min_coverage: float) -> None:
        try:
            coverage = float(min_coverage)
        except (TypeError, ValueError) as exc:
            raise ValueError("minimum camera coverage must be in [0, 1]") from exc
        if not np.isfinite(coverage) or not 0.0 <= coverage <= 1.0:
            raise ValueError("minimum camera coverage must be in [0, 1]")
        self._regions = regions
        self._min_coverage = coverage
        self._best_camera = np.full(regions.region_count, -1, dtype=np.int32)
        self._best_coverage = np.zeros(regions.region_count, dtype=np.float64)
        self._best_quality = np.zeros(regions.region_count, dtype=np.float64)
        self._updated_cameras: set[int] = set()

    def update(
        self,
        camera_id: int,
        visible_face_ids: NDArray[np.int32],
        face_scores: NDArray[np.float32],
    ) -> None:
        if isinstance(camera_id, bool) or not isinstance(camera_id, (int, np.integer)) or camera_id < 0:
            raise ValueError("camera_id must be a nonnegative integer")
        camera = int(camera_id)
        if camera in self._updated_cameras:
            raise ValueError(f"camera {camera} was already aggregated")
        _validate_observation_arrays(
            visible_face_ids, face_scores, len(self._regions.face_region)
        )
        self._updated_cameras.add(camera)
        if not len(visible_face_ids):
            return

        region_ids = self._regions.face_region[visible_face_ids]
        areas = self._regions.face_area[visible_face_ids]
        visible_area = np.bincount(
            region_ids, weights=areas, minlength=self._regions.region_count
        )
        weighted_scores = np.bincount(
            region_ids,
            weights=areas * face_scores.astype(np.float64, copy=False),
            minlength=self._regions.region_count,
        )
        coverage = np.divide(
            visible_area,
            self._regions.region_area,
            out=np.zeros_like(visible_area),
            where=self._regions.region_area > 0.0,
        )
        quality = np.divide(
            weighted_scores,
            visible_area,
            out=np.zeros_like(weighted_scores),
            where=visible_area > 0.0,
        )
        eligible = (coverage >= self._min_coverage) & (quality > 0.0)
        improved = eligible & (
            (quality > self._best_quality)
            | (
                (quality == self._best_quality)
                & ((self._best_camera < 0) | (camera < self._best_camera))
            )
        )
        self._best_camera[improved] = np.int32(camera)
        self._best_coverage[improved] = coverage[improved]
        self._best_quality[improved] = quality[improved]

    def finalize(self) -> RegionSelection:
        return RegionSelection(
            _owned_readonly(self._best_camera, np.dtype(np.int32)),
            _owned_readonly(self._best_coverage, np.dtype(np.float64)),
            _owned_readonly(self._best_quality, np.dtype(np.float64)),
        )


class StrictRegionFaceAssignment:
    """Assign faces only from the camera selected by their region."""

    def __init__(
        self,
        face_region: NDArray[np.int32],
        region_camera: NDArray[np.int32],
    ) -> None:
        if face_region.dtype != np.int32 or face_region.ndim != 1:
            raise ValueError("face_region must be a 1D int32 array")
        if region_camera.dtype != np.int32 or region_camera.ndim != 1:
            raise ValueError("region_camera must be a 1D int32 array")
        if len(face_region) and (
            int(face_region.min()) < 0 or int(face_region.max()) >= len(region_camera)
        ):
            raise ValueError("face_region contains out-of-range region ids")
        if np.any(region_camera < -1):
            raise ValueError("region_camera must contain -1 or nonnegative ids")
        self._face_region = np.array(face_region, copy=True)
        self._region_camera = np.array(region_camera, copy=True)
        self._best_camera = np.full(len(face_region), -1, dtype=np.int32)
        self._best_score = np.zeros(len(face_region), dtype=np.float32)
        self._updated_cameras: set[int] = set()

    def update(
        self,
        camera_id: int,
        visible_face_ids: NDArray[np.int32],
        face_scores: NDArray[np.float32],
    ) -> None:
        if isinstance(camera_id, bool) or not isinstance(camera_id, (int, np.integer)) or camera_id < 0:
            raise ValueError("camera_id must be a nonnegative integer")
        camera = int(camera_id)
        if camera in self._updated_cameras:
            raise ValueError(f"camera {camera} was already assigned")
        _validate_observation_arrays(
            visible_face_ids, face_scores, len(self._face_region)
        )
        self._updated_cameras.add(camera)
        if not len(visible_face_ids):
            return
        selected = (
            self._region_camera[self._face_region[visible_face_ids]] == camera
        ) & (face_scores > 0.0)
        selected_faces = visible_face_ids[selected]
        self._best_camera[selected_faces] = np.int32(camera)
        self._best_score[selected_faces] = face_scores[selected]

    def finalize(self) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
        return (
            _owned_readonly(self._best_camera, np.dtype(np.int32)),
            _owned_readonly(self._best_score, np.dtype(np.float32)),
        )


def region_view_assignments(
    vertices: NDArray[np.float32],
    faces: NDArray[np.int32],
    bundle: CameraBundle,
    regions: FaceRegions,
    raster_size: int,
    min_camera_coverage: float,
    near: float,
    far: float,
    device: object,
    progress: object = None,
    recover_subpixel: bool = False,
    subpixel_depth_rtol: float = 1e-5,
    flat_surface_score_floor: float = 0.0,
) -> tuple[RegionSelection, NDArray[np.int32], NDArray[np.float32]]:
    """Select region cameras, then strictly assign their visible faces."""
    from .ply_preview import iter_camera_face_observations

    if len(regions.face_region) != len(faces):
        raise ValueError("regions and faces must have the same face count")
    observation_args = (
        vertices,
        faces,
        bundle,
        raster_size,
        None,
        near,
        far,
        device,
    )
    observation_options = {}
    if recover_subpixel:
        observation_options.update(recover_subpixel=True, subpixel_depth_rtol=subpixel_depth_rtol)
    if flat_surface_score_floor:
        observation_options["flat_surface_score_floor"] = flat_surface_score_floor
    selector = RegionCameraSelector(regions, min_camera_coverage)
    camera_count = len(bundle.cameras)
    for camera_number, observation in enumerate(
        iter_camera_face_observations(*observation_args, **observation_options), start=1
    ):
        selector.update(
            observation.camera_id,
            observation.visible_face_ids,
            observation.face_scores,
        )
        if progress is not None:
            progress(
                {
                    "pass": 1,
                    "camera_number": camera_number,
                    "camera_count": camera_count,
                    "camera_id": observation.camera_id,
                    "visible_faces": len(observation.visible_face_ids),
                }
            )
    selection = selector.finalize()

    assignment = StrictRegionFaceAssignment(
        regions.face_region, selection.region_camera
    )
    for camera_number, observation in enumerate(
        iter_camera_face_observations(*observation_args, **observation_options), start=1
    ):
        assignment.update(
            observation.camera_id,
            observation.visible_face_ids,
            observation.face_scores,
        )
        if progress is not None:
            progress(
                {
                    "pass": 2,
                    "camera_number": camera_number,
                    "camera_count": camera_count,
                    "camera_id": observation.camera_id,
                    "visible_faces": len(observation.visible_face_ids),
                }
            )
    best_camera, best_score = assignment.finalize()
    return selection, best_camera, best_score


def projected_camera_switch_statistics(
    source_camera: NDArray[np.int32],
    projected_mask: NDArray[np.bool_],
) -> dict[str, dict[str, int | float]]:
    """Measure camera changes between adjacent directly projected texels."""
    if (
        not isinstance(source_camera, np.ndarray)
        or source_camera.dtype != np.int32
        or source_camera.ndim != 2
    ):
        raise ValueError("source_camera must be a 2D int32 array")
    if (
        not isinstance(projected_mask, np.ndarray)
        or projected_mask.dtype != np.bool_
        or projected_mask.shape != source_camera.shape
    ):
        raise ValueError("projected_mask must be bool and match source_camera")

    result: dict[str, dict[str, int | float]] = {}
    for name, left, right, left_mask, right_mask in (
        (
            "horizontal",
            source_camera[:, :-1],
            source_camera[:, 1:],
            projected_mask[:, :-1],
            projected_mask[:, 1:],
        ),
        (
            "vertical",
            source_camera[:-1, :],
            source_camera[1:, :],
            projected_mask[:-1, :],
            projected_mask[1:, :],
        ),
    ):
        valid = left_mask & right_mask
        valid_pairs = int(np.count_nonzero(valid))
        switches = int(np.count_nonzero(valid & (left != right)))
        result[name] = {
            "valid_pairs": valid_pairs,
            "switches": switches,
            "rate": switches / valid_pairs if valid_pairs else 0.0,
        }
    return result


def surface_assignment_statistics(regions: FaceRegions, cameras: np.ndarray) -> dict:
    """Measure support fragmentation on physical edges, independent of UV layout."""
    if cameras.shape != regions.face_region.shape or cameras.dtype != np.int32:
        raise ValueError("cameras must be int32 and match faces")
    adjacency = regions.face_adjacency.tocoo()
    unique = adjacency.row < adjacency.col
    left, right = adjacency.row[unique], adjacency.col[unique]
    projected = cameras >= 0
    transitions = projected[left] != projected[right]
    switches = projected[left] & projected[right] & (cameras[left] != cameras[right])
    counts = {}
    for name, mask in (("projected", projected), ("fallback", ~projected)):
        selected = np.flatnonzero(mask)
        graph = regions.face_adjacency[selected][:, selected]
        count, labels = csgraph.connected_components(graph, directed=False)
        areas = np.bincount(labels, weights=regions.face_area[selected], minlength=count)
        counts[name] = {"components": int(count), "area": float(areas.sum()),
                        "largest_area": float(areas.max()) if count else 0.}
    return {"support_transition_edges": int(transitions.sum()),
            "camera_switch_edges": int(switches.sum()),
            "physical_edges": int(len(left)), "support": counts}


def _validate_region_inputs(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_normal_angle_degrees: float,
) -> float:
    if not isinstance(vertices, np.ndarray) or vertices.dtype != np.float32:
        raise ValueError("vertices must be a float32 array")
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("vertices must have nonempty shape (V, 3)")
    if not np.isfinite(vertices).all():
        raise ValueError("vertices must contain only finite values")
    if not isinstance(faces, np.ndarray) or faces.dtype != np.int32:
        raise ValueError("faces must be an int32 array")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("faces must have nonempty shape (F, 3)")
    if int(faces.min()) < 0 or int(faces.max()) >= len(vertices):
        raise ValueError("face indices must refer to vertices")
    try:
        angle = float(max_normal_angle_degrees)
    except (TypeError, ValueError) as exc:
        raise ValueError("normal angle must be finite and in [0, 180]") from exc
    if not np.isfinite(angle) or not 0.0 <= angle <= 180.0:
        raise ValueError("normal angle must be finite and in [0, 180]")
    return angle


def build_face_regions(
    vertices: NDArray[np.float32],
    faces: NDArray[np.int32],
    max_normal_angle_degrees: float,
    *,
    connect_uv_seams: bool = False,
) -> FaceRegions:
    """Partition faces by manifold shared edges and local normal continuity."""
    angle = _validate_region_inputs(vertices, faces, max_normal_angle_degrees)
    triangles = vertices.astype(np.float64, copy=False)[faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    lengths = np.linalg.norm(cross, axis=1)
    if not np.isfinite(lengths).all():
        raise ValueError("face areas must be finite")
    positive_area = lengths > 0.0
    face_area = 0.5 * lengths
    normals = np.zeros_like(cross)
    np.divide(
        cross,
        lengths[:, None],
        out=normals,
        where=positive_area[:, None],
    )

    # UV seams duplicate vertices, but must not split physical adjacency.
    # Remap only the topology keys; leave exported geometry and UVs untouched.
    topology_faces = faces
    if connect_uv_seams:
        _, inverse = np.unique(vertices, axis=0, return_inverse=True)
        topology_faces = inverse[faces]
    edges = np.concatenate(
        (topology_faces[:, [0, 1]], topology_faces[:, [1, 2]],
         topology_faces[:, [2, 0]]), axis=0
    )
    edges.sort(axis=1)
    edge_faces = np.tile(np.arange(len(faces), dtype=np.int32), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges = edges[order]
    edge_faces = edge_faces[order]
    changes = np.any(edges[1:] != edges[:-1], axis=1)
    starts = np.concatenate(([0], np.flatnonzero(changes) + 1))
    stops = np.concatenate((starts[1:], [len(edges)]))
    two_owner = starts[(stops - starts) == 2]
    left = edge_faces[two_owner]
    right = edge_faces[two_owner + 1]
    dots = np.einsum("ij,ij->i", normals[left], normals[right])
    minimum_dot = np.cos(np.deg2rad(angle))
    compatible = (
        positive_area[left]
        & positive_area[right]
        & (dots >= minimum_dot - 1e-7)
    )
    admitted_edges = np.zeros(len(edges), dtype=bool)
    admitted_starts = two_owner[compatible]
    admitted_edges[admitted_starts] = True
    admitted_edges[admitted_starts + 1] = True
    boundary_face = np.zeros(len(faces), dtype=bool)
    np.logical_or.at(boundary_face, edge_faces, ~admitted_edges)
    left = left[compatible]
    right = right[compatible]

    if len(left):
        rows = np.concatenate((left, right))
        columns = np.concatenate((right, left))
        adjacency = sparse.coo_matrix(
            (np.ones(len(rows), dtype=np.uint8), (rows, columns)),
            shape=(len(faces), len(faces)),
        ).tocsr()
    else:
        adjacency = sparse.csr_matrix((len(faces), len(faces)), dtype=np.uint8)
    adjacency.sort_indices()
    component_count, labels = csgraph.connected_components(
        adjacency, directed=False, return_labels=True
    )
    minimum_face = np.full(component_count, len(faces), dtype=np.int64)
    np.minimum.at(minimum_face, labels, np.arange(len(faces), dtype=np.int64))
    component_order = np.argsort(minimum_face, kind="stable")
    remap = np.empty(component_count, dtype=np.int32)
    remap[component_order] = np.arange(component_count, dtype=np.int32)
    face_region = remap[labels]
    region_face_count = np.bincount(
        face_region, minlength=component_count
    ).astype(np.int64, copy=False)
    region_area = np.bincount(
        face_region, weights=face_area, minlength=component_count
    )
    for array in (adjacency.data, adjacency.indices, adjacency.indptr):
        array.setflags(write=False)

    return FaceRegions(
        face_region=_owned_readonly(face_region, np.dtype(np.int32)),
        face_area=_owned_readonly(face_area, np.dtype(np.float64)),
        region_face_count=_owned_readonly(
            region_face_count, np.dtype(np.int64)
        ),
        region_area=_owned_readonly(region_area, np.dtype(np.float64)),
        face_adjacency=adjacency,
        boundary_face=_owned_readonly(boundary_face, np.dtype(bool)),
    )
