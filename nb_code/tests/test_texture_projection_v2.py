import unittest
import numpy as np

from nb_code.texture_reliability.projection_v2 import depth_compatible, proposal_face_ids, complete_surface_proposals


class ProjectionTests(unittest.TestCase):
    def test_coplanar_neighbor_face_allowed_but_foreground_rejected(self):
        vertices = np.array([[-10,-10,2],[10,-10,2],[0,10,2]],float)
        faces = np.array([[0,1,2]])
        ids = np.zeros((8,8),np.int32)
        points = np.array([[0,0,2],[0,0,3],[100,0,2]])
        k = np.array([[.5,0,.5],[0,.5,.5],[0,0,1]])
        valid = depth_compatible(points,vertices,faces,ids,k)
        np.testing.assert_array_equal(valid,[True,False,False])

    def test_invalid_neighbor_rejects_boundary_footprint(self):
        vertices = np.array([[-10,-10,2],[10,-10,2],[0,10,2]],float)
        ids = np.zeros((8,8),np.int32)
        ids[5,5] = -1
        k = np.array([[.5,0,.5],[0,.5,.5],[0,0,1]])
        valid = depth_compatible(np.array([[.25,.25,2.]]),vertices,np.array([[0,1,2]]),ids,k)
        self.assertFalse(valid[0])

    def test_detection_projection_uses_only_valid_samples(self):
        labels = np.array([[0,1],[1,1]],np.int32)
        result = proposal_face_ids(labels,np.array([[.25,.75],[.75,.25]]),np.array([3,8]),np.array([True,False]))
        np.testing.assert_array_equal(result[1],[3])

    def test_uv_unrepresented_face_is_still_member_of_same_word(self):
        labels = np.ones((8,8),np.int32)
        seeds = {1:np.array([0,2])}
        result = complete_surface_proposals(labels,np.array([[.2,.2],[.3,.2],[.4,.2],[.3,.2]]),
            np.ones(4),np.array([0,0,0,1]),seeds)
        np.testing.assert_array_equal(result[1],[0,1,2])


if __name__ == '__main__':
    unittest.main()
