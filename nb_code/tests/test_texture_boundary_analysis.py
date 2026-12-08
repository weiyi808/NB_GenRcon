import unittest
import numpy as np

from nb_code.texture_reliability.boundary_analysis import boundary_statistics


class BoundaryAnalysisTests(unittest.TestCase):
    def test_prior_cut_is_not_camera_switch(self):
        result = boundary_statistics(np.ones((1,3),bool),np.array([[3,-1,4]]),np.zeros((1,3),int))
        self.assertEqual(result['counts']['new_prior_edges'],2)
        self.assertEqual(result['counts']['same_surface_new_prior_edges'],2)
        self.assertEqual(result['counts']['camera_switch_edges'],0)

    def test_true_physical_boundary_is_separate_from_internal_fragment(self):
        result = boundary_statistics(np.ones((1,2),bool),np.array([[3,-1]]),np.array([[1,2]]))
        self.assertEqual(result['counts']['new_prior_edges'],1)
        self.assertEqual(result['counts']['same_surface_new_prior_edges'],0)

    def test_background_is_not_counted_as_fallback(self):
        result = boundary_statistics(np.array([[1,0]],bool),np.array([[3,-2]]),np.array([[1,-1]]))
        self.assertEqual(result['counts']['new_prior_edges'],0)
