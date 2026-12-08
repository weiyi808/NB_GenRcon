import unittest
import numpy as np

from nb_code.diagnose_texture_occlusion import render_samples


class OcclusionAuditTests(unittest.TestCase):
    def test_saved_render_positions_avoid_rasterization_and_ignore_background_ids(self):
        archive = {'visible':np.array([[1,0]],bool),'original_face_ids':np.array([[1,-1]]),
            'world_positions':np.array([[[1.,2.,3.],[0,0,0]]])}
        positions,atoms = render_samples(archive,np.array([5,7]))
        np.testing.assert_array_equal(positions,[[1,2,3]])
        np.testing.assert_array_equal(atoms,[7])

    def test_invalid_visible_face_cannot_alias_another_atom(self):
        archive = {'visible':np.ones((1,1),bool),'original_face_ids':np.array([[-1]]),'world_positions':np.zeros((1,1,3))}
        with self.assertRaises(ValueError):
            render_samples(archive,np.array([5,7]))
