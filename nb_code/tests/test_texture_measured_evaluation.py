import unittest
import numpy as np

from nb_code.texture_reliability.measured_evaluation import normalize_text, text_statistics, surface_statistics


class MeasuredEvaluationTests(unittest.TestCase):
    def test_ocr_cache_identity_includes_crop_shape(self):
        from nb_code.texture_reliability.evaluation import OCR
        engine = OCR(enabled=False)
        engine.engine = lambda pixels,**kwargs: ([(str(pixels.shape[0]),1.)],None)
        self.assertEqual(engine.read(np.zeros((2,4,3))), '2')
        self.assertEqual(engine.read(np.zeros((4,2,3))), '4')

    def test_unicode_normalization_keeps_chinese_and_fullwidth_digits(self):
        self.assertEqual(normalize_text('\u673a\u5668\u4eba A\uff11\uff12\uff01'), '\u673a\u5668\u4ebaa12')

    def test_fallback_words_remain_in_complete_recovery_denominator(self):
        regions = {'a':np.array([[1,1,0,0]],bool),'b':np.array([[0,0,1,1]],bool)}
        result = text_statistics(regions,np.array([[3,3,-1,-1]]),np.ones((1,4),bool),
            {'a':'\u673a\u5668','b':'\u89c6\u89c9'}, {'a':'\u673a\u5668','b':''}, {'a':'\u673a\u5668','b':'\u89c6\u89c9'})
        self.assertEqual(result['text_region_coverage'],.5)
        self.assertEqual(result['complete_readable_recovery_rate'],.5)
        self.assertEqual(result['cer'],.5)
        self.assertEqual(result['reference_cer'],0.)

    def test_partial_word_and_source_switch_are_separate(self):
        mask = np.ones((1,4),bool)
        result = text_statistics({'a':mask},np.array([[3,4,-1,-1]]),mask,{'a':'ab'})
        self.assertEqual(result['partial_replacement_rate'],1.)
        self.assertEqual(result['multi_source_region_rate'],1.)
        self.assertIsNone(result['cer'])
        self.assertEqual(result['regions'][0]['source_switch_edges'],1)

    def test_missing_geometry_counts_as_uncovered_text(self):
        result = text_statistics({'a':np.ones((1,2),bool)},np.array([[3,3]]),np.array([[1,0]],bool),{'a':'ab'})
        self.assertEqual(result['text_region_coverage'],.5)

    def test_unknown_surface_labels_are_not_assumed_correct(self):
        result = surface_statistics(np.ones((1,4),bool),np.array([[1,1,1,0]]),np.array([[1,2,0,1]]))
        self.assertEqual(result['known_label_fraction'],.5)
        self.assertEqual(result['wrong_surface_rate_known'],.5)
        self.assertEqual(result['wrong_surface_lower_bound'],.25)
        self.assertEqual(result['wrong_surface_upper_bound'],.75)

    def test_reject_everything_does_not_produce_zero_error_score(self):
        result = surface_statistics(np.zeros((2,2),bool),np.ones((2,2),int),np.ones((2,2),int))
        self.assertIsNone(result['wrong_surface_rate_known'])
        self.assertIsNone(result['wrong_surface_upper_bound'])

    def test_partial_ocr_results_cannot_improve_denominator(self):
        mask = np.array([[1,0]],bool)
        result = text_statistics({'a':mask,'b':~mask},np.array([[3,3]]),np.ones((1,2),bool),
            {'a':'a','b':'b'},{'a':'a'})
        self.assertIsNone(result['cer'])
        self.assertIsNone(result['complete_readable_recovery_rate'])

    def test_overlapping_word_boxes_use_union_for_pixel_coverage(self):
        result = text_statistics({'a':np.array([[1,1,0]],bool),'b':np.array([[0,1,1]],bool)},
            np.array([[3,-1,-1]]),np.ones((1,3),bool),{'a':'a','b':'b'})
        self.assertAlmostEqual(result['text_region_coverage'],1/3)
        self.assertEqual(result['text_region_pixels_union'],3)

    def test_empty_text_region_is_rejected(self):
        with self.assertRaises(ValueError):
            text_statistics({'a':np.zeros((1,2),bool)},np.array([[3,3]]),np.ones((1,2),bool),{'a':'a'})
