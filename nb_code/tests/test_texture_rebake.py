import unittest
import numpy as np

from nb_code.rebake_texture import rejected_pairs


class RebakeTests(unittest.TestCase):
    def test_one_invalid_sample_rejects_only_its_atomic_source(self):
        atoms = np.array([2,2,3,4])
        labels = np.array([0,0,5,5,1])
        self.assertEqual(rejected_pairs(atoms,labels,np.array([True,False,True,True])),[(2,5)])

    def test_all_valid_keeps_all_labels(self):
        self.assertEqual(rejected_pairs(np.array([0,1]),np.array([1,2]),np.ones(2,bool)),[])


if __name__ == '__main__':
    unittest.main()
