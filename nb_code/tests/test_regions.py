import unittest
from unittest import mock

import numpy as np
from scipy import sparse

from nb_code.texture_projection import regions as regions_module
from nb_code.texture_projection.regions import (
    FaceRegions,
    RegionCameraSelector,
    RegionSelection,
    StrictRegionFaceAssignment,
    build_face_regions,
    projected_camera_switch_statistics,
    region_view_assignments,
)
from nb_code.texture_projection.ply_preview import CameraFaceObservation
from nb_code.texture_projection.types import Camera, CameraBundle


class FaceRegionTests(unittest.TestCase):
    def test_joins_only_manifold_shared_edges_with_compatible_normals(self):
        vertices = np.array(
            [
                [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                [2, 1, 0], [3, 0, 0], [4, 0, 0], [3, 1, 0],
            ],
            dtype=np.float32,
        )
        faces = np.array(
            [[0, 1, 2], [1, 3, 2], [3, 4, 1], [5, 6, 7]],
            dtype=np.int32,
        )

        regions = build_face_regions(vertices, faces, 20.0)

        np.testing.assert_array_equal(regions.face_region, [0, 0, 1, 2])
        np.testing.assert_array_equal(regions.region_face_count, [2, 1, 1])
        np.testing.assert_array_equal(
            regions.face_adjacency.toarray(),
            np.array(
                [
                    [0, 1, 0, 0],
                    [1, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                ],
                dtype=np.uint8,
            ),
        )
        np.testing.assert_array_equal(
            regions.boundary_face, [True, True, True, True]
        )
        self.assertEqual(regions.region_count, 3)
        for array in (
            regions.face_region,
            regions.face_area,
            regions.region_face_count,
            regions.region_area,
        ):
            self.assertTrue(array.flags.owndata)
            self.assertFalse(array.flags.writeable)
        for array in (
            regions.face_adjacency.data,
            regions.face_adjacency.indices,
            regions.face_adjacency.indptr,
        ):
            self.assertFalse(array.flags.writeable)

    def test_closed_manifold_has_no_region_boundary_faces(self):
        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        faces = np.array(
            [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            dtype=np.int32,
        )

        regions = build_face_regions(vertices, faces, 180.0)

        self.assertEqual(regions.region_count, 1)
        self.assertFalse(regions.boundary_face.any())
        np.testing.assert_array_equal(
            np.diff(regions.face_adjacency.indptr), [3, 3, 3, 3]
        )

    def test_normal_threshold_is_inclusive(self):
        angle = np.deg2rad(20.0)
        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0],
             [0, np.cos(angle), np.sin(angle)]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int32)

        self.assertEqual(build_face_regions(vertices, faces, 20.0).region_count, 1)
        self.assertEqual(build_face_regions(vertices, faces, 19.9).region_count, 2)

    def test_nonmanifold_edge_does_not_connect_any_owner(self):
        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0],
             [0, -1, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        faces = np.array(
            [[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int32
        )

        regions = build_face_regions(vertices, faces, 180.0)

        np.testing.assert_array_equal(regions.face_region, [0, 1, 2])

    def test_rejects_invalid_geometry_and_thresholds(self):
        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32
        )
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        cases = (
            (vertices.astype(np.float64), faces, 20.0, "float32"),
            (vertices, faces.astype(np.int64), 20.0, "int32"),
            (vertices, np.array([[0, 1, 3]], np.int32), 20.0, "indices"),
            (vertices, faces, -1.0, "angle"),
            (vertices, faces, np.nan, "angle"),
        )
        for test_vertices, test_faces, angle, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    build_face_regions(test_vertices, test_faces, angle)

    def test_degenerate_face_is_isolated_and_never_selects_a_camera(self):
        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int32)

        regions = build_face_regions(vertices, faces, 180.0)
        np.testing.assert_array_equal(regions.face_region, [0, 1])
        np.testing.assert_allclose(regions.face_area, [0.5, 0.0])
        np.testing.assert_allclose(regions.region_area, [0.5, 0.0])

        selector = RegionCameraSelector(regions, 0.0)
        selector.update(
            3,
            np.array([0, 1], dtype=np.int32),
            np.array([1.0, 10.0], dtype=np.float32),
        )
        selection = selector.finalize()
        np.testing.assert_array_equal(selection.region_camera, [3, -1])
        np.testing.assert_allclose(selection.region_coverage, [1.0, 0.0])
        np.testing.assert_allclose(selection.region_quality, [1.0, 0.0])


class RegionCameraSelectionTests(unittest.TestCase):
    @staticmethod
    def _regions():
        arrays = (
            np.array([0, 0, 1], np.int32),
            np.array([9.0, 1.0, 1.0], np.float64),
            np.array([2, 1], np.int64),
            np.array([10.0, 1.0], np.float64),
        )
        for array in arrays:
            array.setflags(write=False)
        return FaceRegions(*arrays)

    def test_selector_uses_area_coverage_and_ascending_camera_ties(self):
        selector = RegionCameraSelector(self._regions(), 0.60)
        selector.update(7, np.array([0], np.int32), np.array([2.0], np.float32))
        selector.update(3, np.array([0], np.int32), np.array([2.0], np.float32))

        selection = selector.finalize()

        np.testing.assert_array_equal(selection.region_camera, [3, -1])
        np.testing.assert_allclose(selection.region_coverage, [0.9, 0.0])
        np.testing.assert_allclose(selection.region_quality, [2.0, 0.0])

    def test_selector_quality_is_weighted_by_visible_surface_area(self):
        selector = RegionCameraSelector(self._regions(), 1.0)
        selector.update(
            1, np.array([0, 1], np.int32), np.array([1.0, 9.0], np.float32)
        )
        selector.update(
            2, np.array([0, 1], np.int32), np.array([2.0, 2.0], np.float32)
        )

        selection = selector.finalize()

        self.assertEqual(selection.region_camera[0], 2)
        self.assertAlmostEqual(selection.region_quality[0], 2.0)

    def test_strict_assignment_never_substitutes_another_camera(self):
        assignment = StrictRegionFaceAssignment(
            np.array([0, 0, 1], np.int32),
            np.array([3, 7], np.int32),
        )
        assignment.update(
            3, np.array([0], np.int32), np.array([4.0], np.float32)
        )
        assignment.update(
            7, np.array([1, 2], np.int32), np.array([8.0, 5.0], np.float32)
        )

        cameras, scores = assignment.finalize()

        np.testing.assert_array_equal(cameras, [3, -1, 7])
        np.testing.assert_allclose(scores, [4.0, 0.0, 5.0])

    def test_selector_rejects_duplicate_camera_updates_and_bad_coverage(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            RegionCameraSelector(self._regions(), 1.1)
        selector = RegionCameraSelector(self._regions(), 0.5)
        selector.update(1, np.array([0], np.int32), np.array([1.0], np.float32))
        with self.assertRaisesRegex(ValueError, "already"):
            selector.update(1, np.array([1], np.int32), np.array([1.0], np.float32))


class RegionDiagnosticTests(unittest.TestCase):
    def test_counts_only_adjacent_pairs_with_two_direct_projections(self):
        cameras = np.array(
            [[1, 1, -1], [2, 2, 2], [2, 3, 3]], dtype=np.int32
        )
        projected = np.array(
            [[True, True, False], [True, True, True], [False, True, True]]
        )

        statistics = projected_camera_switch_statistics(cameras, projected)

        self.assertEqual(statistics["horizontal"]["valid_pairs"], 4)
        self.assertEqual(statistics["horizontal"]["switches"], 0)
        self.assertAlmostEqual(statistics["horizontal"]["rate"], 0.0)
        self.assertEqual(statistics["vertical"]["valid_pairs"], 4)
        self.assertEqual(statistics["vertical"]["switches"], 4)
        self.assertAlmostEqual(statistics["vertical"]["rate"], 1.0)


class RegionViewAssignmentTests(unittest.TestCase):
    def test_two_pass_assignment_uses_only_each_regions_selected_camera(self):
        arrays = (
            np.array([0, 0, 1], np.int32),
            np.array([9.0, 1.0, 1.0], np.float64),
            np.array([2, 1], np.int64),
            np.array([10.0, 1.0], np.float64),
        )
        regions = FaceRegions(*arrays)
        cameras = tuple(
            Camera(index, None, np.eye(3), np.eye(4), 1, 1)
            for index in (3, 7)
        )
        bundle = CameraBundle(cameras, np.eye(4))
        observations = (
            CameraFaceObservation(
                3, np.array([0], np.int32), np.array([2.0], np.float32)
            ),
            CameraFaceObservation(
                7, np.array([1, 2], np.int32), np.array([8.0, 3.0], np.float32)
            ),
        )

        with mock.patch(
            "nb_code.texture_projection.ply_preview.iter_camera_face_observations",
            side_effect=(iter(observations), iter(observations)),
        ) as iterator:
            selection, face_camera, face_score = region_view_assignments(
                np.zeros((3, 3), np.float32),
                np.zeros((3, 3), np.int32),
                bundle,
                regions,
                8,
                0.60,
                0.01,
                1000.0,
                "cpu",
            )

        self.assertEqual(iterator.call_count, 2)
        np.testing.assert_array_equal(selection.region_camera, [3, 7])
        np.testing.assert_array_equal(face_camera, [3, -1, 7])
        np.testing.assert_allclose(face_score, [2.0, 0.0, 3.0])


class RegionAssignmentRegularizationTests(unittest.TestCase):
    @staticmethod
    def _chain(face_count, boundary=None):
        rows = np.arange(face_count - 1, dtype=np.int32)
        columns = rows + 1
        adjacency = sparse.coo_matrix(
            (
                np.ones(2 * len(rows), dtype=np.uint8),
                (
                    np.concatenate((rows, columns)),
                    np.concatenate((columns, rows)),
                ),
            ),
            shape=(face_count, face_count),
        ).tocsr()
        if boundary is None:
            boundary = np.zeros(face_count, dtype=bool)
            boundary[[0, -1]] = True
        return FaceRegions(
            face_region=np.zeros(face_count, dtype=np.int32),
            face_area=np.ones(face_count, dtype=np.float64),
            region_face_count=np.array([face_count], dtype=np.int64),
            region_area=np.array([float(face_count)], dtype=np.float64),
            face_adjacency=adjacency,
            boundary_face=np.asarray(boundary, dtype=bool),
        )

    @staticmethod
    def _selection():
        return RegionSelection(
            region_camera=np.array([3], dtype=np.int32),
            region_coverage=np.array([0.8], dtype=np.float64),
            region_quality=np.array([2.5], dtype=np.float64),
        )

    @staticmethod
    def _assignments(projected):
        projected = np.asarray(projected, dtype=bool)
        cameras = np.where(projected, 3, -1).astype(np.int32)
        scores = np.where(projected, 4.0, 0.0).astype(np.float32)
        return cameras, scores

    def test_removes_only_projected_components_below_area_ratio(self):
        regions = self._chain(6)
        cameras, scores = self._assignments(
            [True, True, False, False, True, False]
        )

        result = regions_module.regularize_region_assignments(
            regions,
            self._selection(),
            cameras,
            scores,
            min_projected_component_area_ratio=0.2,
            max_fallback_hole_area_ratio=0.0,
        )

        np.testing.assert_array_equal(
            result.face_camera, [3, 3, -1, -1, -1, -1]
        )
        np.testing.assert_array_equal(
            result.face_change, [0, 0, 0, 0, -1, 0]
        )
        self.assertEqual(result.removed_component_count, 1)
        self.assertEqual(result.removed_face_count, 1)
        self.assertAlmostEqual(result.removed_area, 1.0)

    def test_fills_only_small_enclosed_fallback_component(self):
        regions = self._chain(5)
        cameras, scores = self._assignments(
            [True, True, False, True, True]
        )

        result = regions_module.regularize_region_assignments(
            regions,
            self._selection(),
            cameras,
            scores,
            min_projected_component_area_ratio=0.0,
            max_fallback_hole_area_ratio=0.21,
        )

        np.testing.assert_array_equal(result.face_camera, [3, 3, 3, 3, 3])
        self.assertAlmostEqual(result.face_score[2], 2.5)
        np.testing.assert_array_equal(result.face_change, [0, 0, 1, 0, 0])
        self.assertEqual(result.filled_component_count, 1)
        self.assertEqual(result.filled_face_count, 1)

    def test_never_fills_fallback_component_touching_region_boundary(self):
        regions = self._chain(5)
        cameras, scores = self._assignments(
            [False, True, True, True, True]
        )

        result = regions_module.regularize_region_assignments(
            regions,
            self._selection(),
            cameras,
            scores,
            min_projected_component_area_ratio=0.0,
            max_fallback_hole_area_ratio=0.5,
        )

        np.testing.assert_array_equal(result.face_camera, cameras)
        self.assertEqual(result.filled_component_count, 0)

    def test_removal_and_filling_are_decided_from_original_assignment(self):
        regions = self._chain(5, boundary=np.zeros(5, dtype=bool))
        cameras, scores = self._assignments(
            [True, False, True, True, True]
        )

        result = regions_module.regularize_region_assignments(
            regions,
            self._selection(),
            cameras,
            scores,
            min_projected_component_area_ratio=0.25,
            max_fallback_hole_area_ratio=0.25,
        )

        np.testing.assert_array_equal(result.face_change, [-1, 1, 0, 0, 0])
        np.testing.assert_array_equal(result.face_camera, [-1, 3, 3, 3, 3])
        self.assertEqual(result.transition_edges_before, 2)
        self.assertEqual(result.transition_edges_after, 1)

    def test_zero_thresholds_return_equal_owned_readonly_assignments(self):
        regions = self._chain(3)
        cameras, scores = self._assignments([True, False, True])

        result = regions_module.regularize_region_assignments(
            regions,
            self._selection(),
            cameras,
            scores,
            min_projected_component_area_ratio=0.0,
            max_fallback_hole_area_ratio=0.0,
        )

        np.testing.assert_array_equal(result.face_camera, cameras)
        np.testing.assert_array_equal(result.face_score, scores)
        self.assertFalse(result.face_change.any())
        for array in (result.face_camera, result.face_score, result.face_change):
            self.assertTrue(array.flags.owndata)
            self.assertFalse(array.flags.writeable)

    def test_rejects_invalid_thresholds_or_missing_topology(self):
        regions = self._chain(3)
        cameras, scores = self._assignments([True, False, True])
        for minimum, maximum in ((-0.1, 0.0), (0.0, 1.1), (np.nan, 0.0)):
            with self.subTest(minimum=minimum, maximum=maximum):
                with self.assertRaisesRegex(ValueError, "ratio"):
                    regions_module.regularize_region_assignments(
                        regions,
                        self._selection(),
                        cameras,
                        scores,
                        min_projected_component_area_ratio=minimum,
                        max_fallback_hole_area_ratio=maximum,
                    )

        without_topology = FaceRegions(
            regions.face_region,
            regions.face_area,
            regions.region_face_count,
            regions.region_area,
        )
        with self.assertRaisesRegex(ValueError, "topology"):
            regions_module.regularize_region_assignments(
                without_topology,
                self._selection(),
                cameras,
                scores,
                min_projected_component_area_ratio=0.1,
                max_fallback_hole_area_ratio=0.1,
            )

        invalid_cameras = cameras.copy()
        invalid_cameras[1] = -2
        with self.assertRaisesRegex(ValueError, "camera IDs"):
            regions_module.regularize_region_assignments(
                regions,
                self._selection(),
                invalid_cameras,
                scores,
                min_projected_component_area_ratio=0.1,
                max_fallback_hole_area_ratio=0.1,
            )

        cross_region = FaceRegions(
            face_region=np.array([0, 1], dtype=np.int32),
            face_area=np.ones(2, dtype=np.float64),
            region_face_count=np.ones(2, dtype=np.int64),
            region_area=np.ones(2, dtype=np.float64),
            face_adjacency=sparse.csr_matrix(
                np.array([[0, 1], [1, 0]], dtype=np.uint8)
            ),
            boundary_face=np.zeros(2, dtype=bool),
        )
        cross_selection = RegionSelection(
            region_camera=np.array([3, 3], dtype=np.int32),
            region_coverage=np.array([0.8, 0.8], dtype=np.float64),
            region_quality=np.array([2.5, 2.5], dtype=np.float64),
        )
        cross_cameras, cross_scores = self._assignments([True, True])
        with self.assertRaisesRegex(ValueError, "cross region"):
            regions_module.regularize_region_assignments(
                cross_region,
                cross_selection,
                cross_cameras[:2],
                cross_scores[:2],
                min_projected_component_area_ratio=0.1,
                max_fallback_hole_area_ratio=0.1,
            )


if __name__ == "__main__":
    unittest.main()
