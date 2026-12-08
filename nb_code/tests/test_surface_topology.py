"""Physical adjacency must survive UV vertex duplication without moving vertices."""
import unittest
import numpy as np
from nb_code.texture_projection.regions import build_face_regions, surface_assignment_statistics


class SurfaceTopologyTests(unittest.TestCase):
    def test_support_metrics_count_physical_seam_transition(self):
        vertices = np.array([[0,0,0], [1,0,0], [0,1,0],
                             [1,0,0], [1,1,0], [0,1,0]], dtype=np.float32)
        faces = np.array([[0,1,2], [3,4,5]], dtype=np.int32)
        regions = build_face_regions(vertices, faces, 20, connect_uv_seams=True)
        mixed = surface_assignment_statistics(regions, np.array([0, -1], dtype=np.int32))
        self.assertEqual(mixed["support_transition_edges"], 1)
        self.assertEqual(mixed["support"]["projected"]["components"], 1)
        complete = surface_assignment_statistics(regions, np.array([0, 0], dtype=np.int32))
        self.assertEqual(complete["support_transition_edges"], 0)
        self.assertEqual(complete["support"]["fallback"]["components"], 0)

    def test_uv_seam_connects_without_mutating_inputs(self):
        vertices = np.array([[0,0,0], [1,0,0], [0,1,0],
                             [1,0,0], [1,1,0], [0,1,0]], dtype=np.float32)
        faces = np.array([[0,1,2], [3,4,5]], dtype=np.int32)
        before = vertices.copy(), faces.copy()
        self.assertEqual(build_face_regions(vertices, faces, 20).region_count, 2)
        self.assertEqual(build_face_regions(vertices, faces, 20,
                         connect_uv_seams=True).region_count, 1)
        np.testing.assert_array_equal(vertices, before[0])
        np.testing.assert_array_equal(faces, before[1])

    def test_nearby_parallel_surfaces_stay_separate(self):
        vertices = np.array([[0,0,0], [1,0,0], [0,1,0],
                             [0,0,.001], [1,0,.001], [0,1,.001]], dtype=np.float32)
        faces = np.array([[0,1,2], [3,4,5]], dtype=np.int32)
        self.assertEqual(build_face_regions(vertices, faces, 20,
                         connect_uv_seams=True).region_count, 2)

    def test_fold_stays_separate(self):
        vertices = np.array([[0,0,0], [1,0,0], [0,1,0],
                             [1,0,0], [0,0,0], [0,0,1]], dtype=np.float32)
        faces = np.array([[0,1,2], [3,4,5]], dtype=np.int32)
        self.assertEqual(build_face_regions(vertices, faces, 20,
                         connect_uv_seams=True).region_count, 2)

    def test_nonmanifold_edge_is_not_bridged(self):
        vertices = np.array([[0,0,0], [1,0,0], [0,1,0],
                             [1,0,0], [0,0,0], [0,-1,0],
                             [0,0,0], [1,0,0], [1,1,0]], dtype=np.float32)
        faces = np.array([[0,1,2], [3,4,5], [6,7,8]], dtype=np.int32)
        self.assertEqual(build_face_regions(vertices, faces, 20,
                         connect_uv_seams=True).region_count, 3)
