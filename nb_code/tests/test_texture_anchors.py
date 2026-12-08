import unittest
import itertools
import numpy as np

from nb_code.texture_reliability.anchors import solve_surface_anchors
from nb_code.texture_reliability.joint_v2 import potts_energy


class AnchorTests(unittest.TestCase):
    def test_shared_source_or_prior_matches_restricted_exhaustive(self):
        unary = np.array([[0.,-.8,-.2],[0.,-.3,-.9],[0.,-.1,-.4]])
        edges = np.array([[0,1],[1,2]],np.int32)
        weights = np.array([.1,.1])
        feasible = np.ones(unary.shape,bool)
        feasible[1,1] = False
        result = solve_surface_anchors(unary,edges,weights,feasible,np.zeros(3,int))
        allowed = [np.array(x) for x in itertools.product(range(3),repeat=3)
            if len(set(x)-{0})<=1 and all(feasible[i,v] for i,v in enumerate(x))]
        self.assertAlmostEqual(result.energy,min(potts_energy(x,unary,edges,weights) for x in allowed))
        self.assertLessEqual(len(set(result.labels)-{0}),1)

    def test_disconnected_surfaces_can_choose_different_sources(self):
        result = solve_surface_anchors(np.array([[0.,-1.,0.],[0.,0.,-1.]]),
            np.empty((0,2),int),np.empty(0),np.ones((2,3),bool),np.array([0,1]))
        np.testing.assert_array_equal(result.labels,[1,2])


if __name__ == '__main__':
    unittest.main()
