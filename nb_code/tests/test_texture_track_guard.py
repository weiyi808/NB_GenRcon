import unittest

import numpy as np

from nb_code.texture_reliability.track_guard import aggregate_track_risk, guard_surface_labels, compact_surface_ids


class TrackGuardTests(unittest.TestCase):
    def test_sparse_surface_ids_compact_without_merging(self):
        mapped, keys = compact_surface_ids(np.array([0, 29110, 0, 724]))
        np.testing.assert_array_equal(keys, [0, 724, 29110])
        np.testing.assert_array_equal(mapped, [0, 2, 0, 1])
        with self.assertRaises(ValueError):
            compact_surface_ids(np.array([-1, 3]))
    def test_consensus_blocks_whole_surface_not_triangles(self):
        surfaces = np.repeat([0, 1], 24)
        points = np.tile(np.arange(24), 2)
        cameras = np.tile(np.repeat(np.arange(3), 8), 2)
        parameters = np.r_[np.full(24, .5), np.ones(24)]
        audit = aggregate_track_risk(surfaces, points, cameras, parameters, 3)
        np.testing.assert_array_equal(audit['blocked'], [True, False, False])
        labels = np.array([1, 2, 0, 2, 3])
        np.testing.assert_array_equal(guard_surface_labels(labels, np.array([0, 0, 0, 1, 2]), audit['blocked']),
                                      [0, 0, 0, 2, 3])
        np.testing.assert_array_equal(labels, [1, 2, 0, 2, 3])

    def test_repeated_point_or_single_camera_cannot_establish_consensus(self):
        surfaces = np.zeros(30, dtype=int)
        parameters = np.full(30, .5)
        one_point = aggregate_track_risk(surfaces, np.zeros(30, int), np.arange(30) % 3, parameters, 1)
        one_camera = aggregate_track_risk(surfaces, np.arange(30), np.zeros(30, int), parameters, 1)
        self.assertFalse(one_point['blocked'][0])
        self.assertFalse(one_camera['blocked'][0])

    def test_misses_late_hits_and_disagreement_do_not_block(self):
        surfaces = np.r_[np.zeros(30, int), np.ones(30, int), -1]
        points = np.arange(61)
        cameras = np.arange(61) % 3
        parameters = np.r_[np.full(20, .5), np.ones(10), np.full(30, 1.5), np.nan]
        audit = aggregate_track_risk(surfaces, points, cameras, parameters, 3)
        self.assertFalse(audit['blocked'].any())
        np.testing.assert_array_equal(audit['hit_observations'], [30, 30, 0])
        np.testing.assert_array_equal(audit['late_observations'], [0, 30, 0])

    def test_invalid_shapes_ids_and_thresholds_are_rejected(self):
        args = [np.zeros(3, int), np.arange(3), np.arange(3), np.ones(3), 1]
        for kwargs in ({'depth_rtol': -1}, {'contradiction_fraction': 1.1}, {'min_points': 0}, {'min_cameras': 0}):
            with self.assertRaises(ValueError):
                aggregate_track_risk(*args, **kwargs)
        with self.assertRaises(ValueError):
            aggregate_track_risk(np.ones(3, int), *args[1:])
        with self.assertRaises(ValueError):
            guard_surface_labels(np.ones(2, int), np.zeros(1, int), np.array([True]))

    def test_exact_rays_distinguish_false_foreground_from_supported_plane(self):
        from nb_code.texture_reliability.visibility import ExactVisibility
        xy = np.array([[x, y] for x in [-.2, 0., .2, .4] for y in [-.2, 0., .2, .4]])
        points = np.column_stack((xy, np.ones(len(xy))))
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        for depth, expected in [(.5, True), (1., False), (1.5, False)]:
            vertices = np.array([[-2., -2., depth], [2., -2., depth],
                                 [2., 2., depth], [-2., 2., depth]])
            rays = ExactVisibility(vertices, faces)
            parameters = []
            for shift in [-.1, 0., .1]:
                parameters.extend(rays.classify(points, np.array([shift, 0., 0.]))['ray_parameter'])
            n = len(points)
            risk = aggregate_track_risk(np.zeros(3 * n, int), np.tile(np.arange(n), 3),
                                        np.repeat(np.arange(3), n), np.array(parameters), 1)
            self.assertEqual(bool(risk['blocked'][0]), expected)
