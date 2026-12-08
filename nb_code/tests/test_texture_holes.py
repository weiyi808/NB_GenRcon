import unittest
import numpy as np

from nb_code.texture_reliability.holes import enclosed_source_holes, compatible_offset


class HoleTests(unittest.TestCase):
    def test_isolated_prior_atom_is_not_a_hole(self):
        self.assertEqual(enclosed_source_holes(np.array([0]),np.empty((0,2),int)),{})

    def test_only_supported_hole_with_single_anchor_is_proposed(self):
        labels = np.array([2,0,2,0])
        edges = np.array([[0,1],[1,2],[2,3]])
        self.assertEqual(enclosed_source_holes(labels,edges),{1:2})

    def test_cross_source_boundary_is_not_filled(self):
        self.assertEqual(enclosed_source_holes(np.array([1,0,2]),np.array([[0,1],[1,2]])),{})

    def test_bounded_offset_matches_background_without_camera_averaging(self):
        a = np.full((50,3),100,np.uint8)
        b = np.full((50,3),80,np.uint8)
        offset,error = compatible_offset(a,b,limit=30)
        np.testing.assert_array_equal(offset,[20,20,20])
        self.assertEqual(error,0.)


if __name__ == '__main__':
    unittest.main()
