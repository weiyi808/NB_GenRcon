import unittest
import numpy as np

from nb_code.texture_reliability.evaluation_annotations import polygon_mask, surface_image, text_masks, crop_region


class AnnotationTests(unittest.TestCase):
    def test_shared_word_cannot_be_dropped_from_strict_denominator(self):
        region = {'id':'a','parts':['chunk_006','chunk_007'],'reviewed':True,'transcript':'ab',
            'quad_norm':[[0,0],[1,0],[1,1],[0,1]]}
        with self.assertRaisesRegex(ValueError,'composite'):
            text_masks([region],(8,8),'chunk_006',True)
        self.assertEqual(len(text_masks([region],(8,8),'chunk_006',False)[2]),1)

    def test_missing_surface_annotation_remains_unknown(self):
        self.assertFalse(surface_image([], (8,8)).any())

    def test_overlapping_different_surfaces_become_unknown(self):
        quad = [[0,0],[1,0],[1,1],[0,1]]
        value = surface_image([{'surface_id':1,'polygon_norm':quad},{'surface_id':2,'polygon_norm':quad}],(8,8))
        self.assertFalse(value.any())

    def test_text_parts_are_explicit_not_selected_by_output_support(self):
        regions = [{'id':'a','parts':['chunk_006'],'quad_norm':[[0,0],[.4,0],[.4,.4],[0,.4]],'transcript':'ab'}]
        masks,truth,_ = text_masks(regions,(10,10),'chunk_006',False)
        self.assertEqual(truth,{'a':'ab'})
        self.assertTrue(masks['a'].any())
        self.assertEqual(text_masks(regions,(10,10),'chunk_007',False)[0],{})
        with self.assertRaises(ValueError):
            text_masks(regions,(10,10),'chunk_006',True)

    def test_invalid_polygon_cannot_index_arbitrary_pixels(self):
        with self.assertRaises(ValueError):
            polygon_mask([[0,0],[2,0],[1,1]],(8,8))

    def test_crop_keeps_reference_aspect_not_square_render_aspect(self):
        rgb = np.full((20,20,3),100,np.uint8)
        crop = crop_region(rgb,[[0,0],[1,0],[1,1],[0,1]],[40,20])
        self.assertEqual(crop.shape,(20,40,3))
