import unittest
import numpy as np
from nb_code.texture_projection.subpixel import recover_subpixel_faces


class SubpixelVisibilityTests(unittest.TestCase):
    def check_depth(self, depth, background=False, depth_rtol=1e-5):
        vertices = np.array([[0,0,1], [4,0,1], [0,4,1],
                             [depth,depth,depth], [1.1*depth,depth,depth],
                             [depth,1.1*depth,depth]], dtype=np.float32)
        faces = np.array([[0,1,2], [3,4,5]], dtype=np.int32)
        hits = np.full((4,4), -1 if background else 0, dtype=np.int32)
        return recover_subpixel_faces(vertices, faces, np.eye(3), hits,
                                      np.array([0], dtype=np.int32), depth_rtol)

    def test_coplanar_tiny_face_is_recovered(self):
        np.testing.assert_array_equal(self.check_depth(1), [0,1])

    def test_occluded_tiny_face_is_rejected(self):
        np.testing.assert_array_equal(self.check_depth(1.01), [0])

    def test_silhouette_without_foreground_is_not_filled(self):
        np.testing.assert_array_equal(self.check_depth(1, background=True), [0])

    def test_foreground_mismatch_is_rejected(self):
        np.testing.assert_array_equal(self.check_depth(.99), [0])

    def test_tolerance_trial_still_rejects_separate_surface(self):
        np.testing.assert_array_equal(self.check_depth(1.0005, depth_rtol=1e-4), [0])
        np.testing.assert_array_equal(self.check_depth(1.00005, depth_rtol=1e-4), [0,1])
        np.testing.assert_array_equal(self.check_depth(1.00005), [0])

    def test_overly_permissive_tolerance_is_rejected(self):
        with self.assertRaises(ValueError):
            self.check_depth(1., depth_rtol=.01)
