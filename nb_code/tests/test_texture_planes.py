import unittest
import numpy as np

from nb_code.texture_reliability.planes import group_planes


def record(normal,offset,low,high):
    return {'normal':normal,'offset':offset,'low':low,'high':high,'planar':True}


class PlaneTests(unittest.TestCase):
    def test_adjacent_coplanar_chunks_share_anchor(self):
        values = [record([0,0,1],0,[0,0,0],[1,1,0]),
                  record([0,0,-1],0,[1.01,0,0],[2,1,0])]
        np.testing.assert_array_equal(group_planes(values),[0,0])

    def test_parallel_wall_and_remote_patch_do_not_merge(self):
        values = [record([0,0,1],0,[0,0,0],[1,1,0]),
                  record([0,0,1],.5,[0,0,.5],[1,1,.5]),
                  record([0,0,1],0,[3,0,0],[4,1,0])]
        self.assertEqual(len(np.unique(group_planes(values))),3)


if __name__ == '__main__':
    unittest.main()
