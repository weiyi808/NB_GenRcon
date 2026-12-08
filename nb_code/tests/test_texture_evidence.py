import unittest
import numpy as np
import cv2

from nb_code.texture_reliability.evidence import edge_gain, surface_offsets, apply_offsets
from nb_code.refine_texture_evidence import selection_support, active_seed_surfaces


class EvidenceTests(unittest.TestCase):
    def test_pattern_seed_requires_input_detail_and_feasible_positive_gain(self):
        text = np.array([True,False,False,False])
        detail = np.array([True,True,True,False])
        surfaces = np.array([0,1,2,3])
        gains = np.array([[0.,.01,.1,.1]])
        feasible = np.array([[1,1],[1,1],[1,0],[1,1]],bool)
        np.testing.assert_array_equal(active_seed_surfaces(text,detail,surfaces,gains,feasible,.002,'detail'),[1,1,0,0])
        np.testing.assert_array_equal(active_seed_surfaces(text,detail,surfaces,gains,feasible,.002,'text'),[1,0,0,0])

    def test_surface_propagation_cannot_relabel_background_as_text(self):
        text = np.array([True,False,False])
        detail = np.array([True,True,False])
        selected = selection_support(text,detail,np.array([True,True,False]),'text',True)
        np.testing.assert_array_equal(selected,[True,True,False])
        np.testing.assert_array_equal(text,[True,False,False])
        np.testing.assert_array_equal(detail,[True,True,False])

    def test_matched_view_identical_images_have_zero_gain(self):
        image = np.random.default_rng(4).random((32,32,3)).astype(np.float32)
        np.testing.assert_allclose(edge_gain(image,image),0.,atol=1e-7)

    def test_sharp_input_has_gain_over_blurred_prior(self):
        image = np.zeros((64,64,3),np.float32)
        image[16:48,25:30] = 1
        prior = cv2.GaussianBlur(image,(0,0),3)
        self.assertGreater(float(edge_gain(image,prior).sum()),0.)

    def test_low_frequency_offsets_do_not_blend_or_erase_strokes(self):
        source = np.full((100,3),50,np.uint8)
        source[-10:] = 150
        reference = np.full((100,3),70,np.uint8)
        background = np.ones(100,bool)
        background[-10:] = False
        offsets = surface_offsets(source,reference,np.zeros(100,int),background,limit=30,min_samples=20)
        output = apply_offsets(source,np.zeros(100,int),offsets)
        self.assertTrue((output[0]==70).all())
        self.assertTrue((output[-1]-output[0]==100).all())


if __name__ == '__main__':
    unittest.main()
