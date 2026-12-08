import itertools
import unittest
import numpy as np

from nb_code.texture_reliability.joint_v2 import solve_joint, potts_energy, expansion_move


class JointTests(unittest.TestCase):
    def test_region_candidate_solver_compositor_smoke(self):
        from nb_code.tests.test_texture_surface_v2 import wall
        from nb_code.texture_reliability.surface_v2 import build_surfaces
        from nb_code.texture_reliability.details_v2 import DetailProposal, partition_atoms
        from nb_code.texture_reliability.candidates_v2 import aggregate_candidates, compose_atomic
        vertices,faces = wall()
        atoms = partition_atoms(build_surfaces(vertices,faces),
            [DetailProposal(0,'input-prediction',np.arange(4),.9)],.1)
        valid = np.array([[True,True,False,True],[True,True,True,True]])
        cost,feasible = aggregate_candidates(atoms.face_atom,np.full(4,.25),valid,np.ones((2,4)))
        result = solve_joint(cost,atoms.edges,atoms.boundary_weight,feasible)
        output = compose_atomic(np.full((4,4),100,np.uint8),atoms.face_atom,result.labels,
            np.array([11,26]),{11:(np.full((4,3),120,np.uint8),valid[0]),26:(np.full((4,3),200,np.uint8),valid[1])})
        self.assertTrue(output['support'].all())
        self.assertTrue((output['source']==26).all())
        self.assertEqual(output['rejected'],[])

    def test_binary_matches_exhaustive_with_prior_and_forbidden_candidate(self):
        unary = np.array([[0.,-.7],[0.,-.3],[0.,-.9]])
        edges = np.array([[0,1],[1,2]],np.int32)
        weights = np.array([.4,.4])
        feasible = np.ones(unary.shape,bool)
        feasible[1,1] = False
        result = solve_joint(unary,edges,weights,feasible)
        optimum = min(potts_energy(np.array(x),unary,edges,weights) for x in itertools.product(range(2),repeat=3) if all(feasible[i,v] for i,v in enumerate(x)))
        self.assertAlmostEqual(result.energy,optimum)
        self.assertEqual(result.labels[1],0)

    def test_each_expansion_is_exact_on_small_multilabel_graph(self):
        rng = np.random.default_rng(12)
        for _ in range(15):
            unary = rng.normal(size=(4,3))
            edges = np.array([[0,1],[1,2],[2,3],[0,3]],np.int32)
            weights = rng.random(4)
            labels = rng.integers(0,3,4)
            for alpha in range(3):
                proposal = expansion_move(labels,alpha,unary,edges,weights)
                optimum = min(potts_energy(np.where(x,alpha,labels),unary,edges,weights)
                    for x in itertools.product([False,True],repeat=4))
                self.assertAlmostEqual(potts_energy(proposal,unary,edges,weights),optimum,places=8)

    def test_all_prior_is_identity_and_energy_does_not_increase(self):
        unary = np.array([[0.,1.,2.],[0.,2.,1.]])
        result = solve_joint(unary,np.array([[0,1]]),np.array([10.]),np.ones_like(unary,bool))
        np.testing.assert_array_equal(result.labels,[0,0])
        self.assertTrue(all(a>=b for a,b in zip(result.trace,result.trace[1:])))

    def test_bad_weights_and_empty_prior_feasibility_fail(self):
        unary = np.zeros((2,2))
        for weights,valid in [(np.array([-1.]),np.ones_like(unary,bool)),
                              (np.array([1.]),np.array([[False,True],[True,True]]))]:
            with self.assertRaises(ValueError):
                solve_joint(unary,np.array([[0,1]]),weights,valid)


if __name__ == '__main__':
    unittest.main()
