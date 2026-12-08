import unittest

import numpy as np

from nb_code.evaluate_scannetpp_geometry import depth_metrics, normal_angles, camera_rays, trace_maps


class ScannetppGeometryTests(unittest.TestCase):
    def test_depth_uses_common_pixels_and_reports_missing_separately(self):
        result = depth_metrics(np.array([1., 2., 3., 0.]), np.array([2., 0., 3., 4.]))
        self.assertAlmostEqual(result['mae_m'], .5)
        self.assertAlmostEqual(result['rmse_m'], np.sqrt(.5))
        self.assertAlmostEqual(result['absrel'], .5)
        self.assertAlmostEqual(result['sqrel'], .5)
        self.assertAlmostEqual(result['completeness'], 2/3)

    def test_anonymized_pixels_are_not_scored(self):
        result = depth_metrics(np.array([1., 2.]), np.array([100., 2.]), np.array([False, True]))
        self.assertEqual(result['mae_m'], 0.)
        self.assertEqual(result['gt_pixels'], 1)

    def test_empty_is_unavailable_not_zero_error(self):
        result = depth_metrics(np.array([1.]), np.array([0.]))
        self.assertIsNone(result['mae_m'])
        self.assertEqual(result['completeness'], 0.)

    def test_normal_angles_are_in_degrees(self):
        np.testing.assert_allclose(normal_angles(np.array([[0., 0, 1], [0, 0, 1]]),
                                                np.array([[0., 0, 1], [1, 0, 0]])), [0., 90.])

    def test_rays_preserve_camera_z_and_pixel_centers(self):
        camera = dict(width=2, height=2, intrinsics=[[2., 0, 1], [0, 2., 1], [0, 0, 1.]],
                      world_to_camera=np.eye(4).tolist())
        origin, rays, z_factor, size = camera_rays(camera, 2)
        np.testing.assert_allclose(origin, [0, 0, 0])
        np.testing.assert_allclose(rays[:, 2], z_factor)
        self.assertEqual(size, (2, 2))
        self.assertLess(rays[0, 0], 0)

    def test_exact_plane_depth_and_gt_anonymization(self):
        from nb_code.texture_reliability.visibility import ExactVisibility
        vertices = np.array([[-2., -2., 2.], [2., -2., 2.], [2., 2., 2.], [-2., 2., 2.]])
        rays = ExactVisibility(vertices, np.array([[0, 1, 2], [0, 2, 3]]))
        camera = dict(width=2, height=2, intrinsics=[[2., 0, 1], [0, 2., 1], [0, 0, 1.]],
                      world_to_camera=np.eye(4).tolist())
        origin, directions, z_factor, size = camera_rays(camera, 2)
        depth, normals = trace_maps(rays, origin, directions, z_factor, size)
        np.testing.assert_allclose(depth, 2.)
        self.assertTrue((normals[:, :, 2] == -1).all())
        masked, _ = trace_maps(rays, origin, directions, z_factor, size, np.ones(2, bool))
        self.assertFalse(masked.any())


if __name__ == '__main__':
    unittest.main()
