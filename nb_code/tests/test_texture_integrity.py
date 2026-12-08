import unittest
import numpy as np

from nb_code.texture_reliability.anchors import solve_surface_anchors, integrity_unary


class IntegrityTests(unittest.TestCase):
    def test_wide_reliable_source_beats_cropped_source_without_relaxing_safety(self):
        cost = np.array([[0.,-1.,-.9],[0.,-1.,-.9]])
        valid = np.array([[True,True,True],[True,False,True]])
        adjusted = integrity_unary(cost,np.ones(2,bool),np.ones(2),valid,.3)
        result = solve_surface_anchors(adjusted,np.empty((0,2),int),np.empty(0),valid,np.zeros(2,int))
        np.testing.assert_array_equal(result.labels,[2,2])
        self.assertFalse(valid[1,1])
        np.testing.assert_array_equal(cost[:,0],[0.,0.])

    def test_unobservable_region_is_not_pushed_toward_invalid_sources(self):
        cost = np.zeros((1,2))
        adjusted = integrity_unary(cost,np.array([True]),np.array([1.]),np.array([[True,False]]),100.)
        self.assertEqual(adjusted[0,0],0.)


if __name__ == '__main__':
    unittest.main()
