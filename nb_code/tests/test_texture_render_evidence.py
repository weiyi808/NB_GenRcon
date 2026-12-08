import unittest
import numpy as np

from nb_code.texture_reliability.render_evidence import source_provenance


class RenderEvidenceTests(unittest.TestCase):
    def test_source_crop_uv_recovers_original_photo_pixels(self):
        names = ['part_prior','part_camera026']
        info = {'part_camera026':{'camera_index':26,'crop':[8,18,32,42]}}
        source,pixels = source_provenance(np.array([[-1,0,1]]),np.array([[[0,0],[0,0],[2.5/24,1-2.5/24]]]),names,info)
        np.testing.assert_array_equal(source,[[-2,-1,26]])
        np.testing.assert_allclose(pixels[0,2],[10,20])
        self.assertTrue(np.isnan(pixels[0,:2]).all())

    def test_missing_material_metadata_is_not_guessed(self):
        with self.assertRaises(ValueError):
            source_provenance(np.array([[0]]),np.zeros((1,1,2)),['unknown'],{})

    def test_geometry_background_cannot_be_mistaken_for_prior_or_camera(self):
        source,_ = source_provenance(np.array([[-1]]),np.zeros((1,1,2)),['part_prior'],{})
        self.assertEqual(int(source[0,0]),-2)
