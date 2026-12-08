import unittest
import numpy as np
from scipy import sparse

from nb_code.texture_reliability.observable_domain import replace_background_domain
from nb_code.texture_reliability.photo_uv import check_photo_faces, require_unchanged_sources


class ObservableDomainTests(unittest.TestCase):
    def test_strict_export_cannot_silently_drop_a_requested_source(self):
        with self.assertRaises(ValueError):
            require_unchanged_sources(np.array([0,2,3]),np.array([0,0,3]))
        require_unchanged_sources(np.array([0,2,3]),np.array([0,2,3]))

    def test_valid_face_passes_same_export_guard(self):
        class Rays:
            def classify(self,points,origin,rtol):
                return {'visible':np.ones(len(points),bool)}
        triangle = np.array([[[-.1,-.1,2],[.1,-.1,2],[0,.1,2]]])
        good,error = check_photo_faces(triangle,np.eye(4),np.array([[20,0,50],[0,20,50],[0,0,1]]),100,100,Rays())
        self.assertTrue(good[0])
        self.assertLess(error[0],1e-8)

    def test_only_visible_unprotected_fallback_is_replaced(self):
        adjacency = sparse.diags([np.ones(3),np.ones(3)],[-1,1],shape=(4,4),format='csr')
        result = replace_background_domain(adjacency,np.zeros(4,int),np.array([0]),np.zeros((1,3),int),
            np.array([1,1,0,1],bool),np.array([0,1,0,0],bool),np.full(4,2))
        np.testing.assert_array_equal(result['labels'][result['face_atom']],[2,0,0,2])
        self.assertNotEqual(result['face_atom'][0],result['face_atom'][3])
        self.assertEqual(result['changed_faces'],2)

    def test_existing_photo_and_protected_rgb_offset_are_identical(self):
        adjacency = sparse.csr_matrix(np.ones((3,3))-np.eye(3))
        result = replace_background_domain(adjacency,np.array([0,1,2]),np.array([3,0,0]),
            np.array([[4,5,6],[0,0,0],[0,0,0]]),np.ones(3,bool),np.array([0,1,0],bool),np.full(3,2))
        np.testing.assert_array_equal(result['labels'][result['face_atom']],[3,0,2])
        np.testing.assert_array_equal(result['atom_color_offsets'][result['face_atom'][0]],[4,5,6])

    def test_new_component_cannot_bridge_different_primary_sources(self):
        adjacency = sparse.csr_matrix(np.array([[0,1],[1,0]]))
        result = replace_background_domain(adjacency,np.array([0,0]),np.array([0]),np.zeros((1,3),int),
            np.ones(2,bool),np.zeros(2,bool),np.array([2,3]))
        self.assertNotEqual(result['face_atom'][0],result['face_atom'][1])
        np.testing.assert_array_equal(result['labels'][result['face_atom']],[2,3])

    def test_face_guard_uses_all_four_rays_and_original_pixel_bounds(self):
        class Rays:
            def classify(self,points,origin,rtol):
                self.count = len(points)
                self.tolerance = rtol
                return {'visible':np.array([1,1,1,0],bool)}
        rays = Rays()
        triangle = np.array([[[-.1,-.1,2],[.1,-.1,2],[0,.1,2]]])
        good,_ = check_photo_faces(triangle,np.eye(4),np.array([[20,0,50],[0,20,50],[0,0,1]]),100,100,rays,1e-5,.25)
        self.assertFalse(good[0])
        self.assertEqual(rays.count,4)
        self.assertEqual(rays.tolerance,1e-5)

    def test_face_guard_rejects_outside_vertices_even_if_rays_hit(self):
        class Rays:
            def classify(self,points,origin,rtol):
                return {'visible':np.ones(len(points),bool)}
        triangle = np.array([[[0,0,2],[20,0,2],[0,20,2]]],float)
        good,_ = check_photo_faces(triangle,np.eye(4),np.array([[20,0,50],[0,20,50],[0,0,1]]),100,100,Rays(),1e-5,.25)
        self.assertFalse(good[0])
