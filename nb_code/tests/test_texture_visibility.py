import unittest
import numpy as np

from nb_code.texture_reliability.visibility import ExactVisibility, VISIBLE, OCCLUDED, MISS, INVALID


class VisibilityTests(unittest.TestCase):
    def test_occlusion_audit_exposes_first_hit_identity_without_relaxing_visibility(self):
        vertices = np.array([[-1,-1,1],[1,-1,1],[0,1,1]])
        result = ExactVisibility(vertices,np.array([[0,1,2]])).classify(np.array([[0,0,2.],[10,10,2.]]),np.zeros(3))
        np.testing.assert_array_equal(result['first_hit_face'],[0,-1])
        self.assertAlmostEqual(result['ray_parameter'][0],.5)
        self.assertTrue(np.isnan(result['ray_parameter'][1]))
        self.assertFalse(result['visible'].any())

    def test_tiny_triangle_is_not_lost_to_raster_quantization(self):
        vertices = np.array([[-.01,-.01,2],[.01,-.01,2],[0,.01,2]])
        result = ExactVisibility(vertices,np.array([[0,1,2]])).classify(np.array([[0,0,2.]]),np.zeros(3))
        self.assertTrue(result['visible'][0])
        self.assertEqual(result['reason'][0],VISIBLE)

    def test_foreground_and_miss_are_not_accepted(self):
        vertices = np.array([[-1,-1,1],[1,-1,1],[0,1,1]])
        result = ExactVisibility(vertices,np.array([[0,1,2]])).classify(np.array([[0,0,2.],[10,10,2.]]),np.zeros(3))
        np.testing.assert_array_equal(result['reason'],[OCCLUDED,MISS])
        self.assertFalse(result['visible'].any())

    def test_invalid_and_same_depth_duplicate_are_handled(self):
        vertices = np.array([[-1,-1,2],[1,-1,2],[0,1,2]])
        engine = ExactVisibility(vertices,np.array([[0,1,2],[0,1,2]]))
        result = engine.classify(np.array([[0,0,2.],[0,0,0.],[np.nan,0,1]]),np.zeros(3))
        np.testing.assert_array_equal(result['reason'],[VISIBLE,INVALID,INVALID])


if __name__ == '__main__':
    unittest.main()
