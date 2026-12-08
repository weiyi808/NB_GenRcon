import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np

from nb_code.texture_reliability.candidates_v2 import aggregate_candidates, compose_atomic, save_candidate_cache, load_candidate_cache


class CandidateTests(unittest.TestCase):
    def test_interrupted_cache_is_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'cache'
            with patch('numpy.savez_compressed',side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    save_candidate_cache(path,{}, {'valid':np.array([True])})
            self.assertFalse(path.exists())
            save_candidate_cache(path,{}, {'valid':np.array([True])})

    def test_one_missing_core_sample_rejects_entire_camera_candidate(self):
        ids = np.array([0,0,1])
        cost,feasible = aggregate_candidates(ids,np.ones(3),np.array([[True,False,True]]),np.ones((1,3)))
        self.assertFalse(feasible[0,1])
        self.assertTrue(feasible[:,0].all())
        self.assertTrue(feasible[1,1])
        self.assertLess(cost[1,1],0.)

    def test_final_invalid_sample_does_not_make_pixelwise_holes(self):
        ids = np.array([0,0,1])
        prior = np.full((3,4),100,np.uint8)
        rgb = np.full((3,3),255,np.uint8)
        result = compose_atomic(prior,ids,np.array([1,1]),np.array([26]),{26:(rgb,np.array([True,False,True]))})
        np.testing.assert_array_equal(result['rgba'][:2],prior[:2])
        self.assertFalse(result['support'][:2].any())
        self.assertTrue(result['support'][2])
        self.assertEqual(result['rejected'],[(0,1)])

    def test_cache_rejects_gt_and_changed_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'cache'
            metadata = {'scope':'development','source_hashes':{'mesh':'abc'},'config':{'atlas_size':64}}
            arrays = {'atom_ids':np.array([0]),'valid':np.array([[True]])}
            save_candidate_cache(path,metadata,arrays)
            loaded = load_candidate_cache(path,metadata)
            np.testing.assert_array_equal(loaded['atom_ids'],arrays['atom_ids'])
            with self.assertRaisesRegex(ValueError,'fingerprint'):
                load_candidate_cache(path,{**metadata,'config':{'atlas_size':128}})
            with self.assertRaisesRegex(ValueError,'forbidden'):
                save_candidate_cache(Path(directory)/'bad',metadata,{'target_rgb':np.zeros(3)})


if __name__ == '__main__':
    unittest.main()
