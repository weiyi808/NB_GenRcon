import unittest
import numpy as np

from nb_code.texture_reliability.boundary_analysis import check_analysis_mapping,check_render_attribution


class AnalysisMappingTests(unittest.TestCase):
    def test_render_sources_must_match_exported_original_face_ids(self):
        actual = {'face_labels':np.array([1,0]),'camera_ids':np.array([26,48])}
        evidence = {'visible':np.array([[1,1,0]],bool),'original_face_ids':np.array([[0,1,-1]]),
            'source_camera':np.array([[26,-1,-2]])}
        check_render_attribution(evidence,actual)
        evidence['source_camera'][0,0] = 48
        with self.assertRaises(ValueError):
            check_render_attribution(evidence,actual)

    def test_swapped_candidate_sources_fail_even_with_same_geometry(self):
        actual = {'face_labels':np.array([0,1]),'camera_ids':np.array([26])}
        evidence = {'visible':np.ones((1,2),bool),'original_face_ids':np.array([[0,1]]),
            'source_camera':np.array([[26,-1]])}
        with self.assertRaises(ValueError):
            check_render_attribution(evidence,actual)

    def fixture(self):
        state = {'face_atom':np.array([0,0]),'camera_ids':np.array([26,48])}
        actual = {'face_atom':np.array([0,1]),'atom_labels':np.array([0,2]),'face_labels':np.array([0,2]),'camera_ids':np.array([26,48])}
        manifest = {'part':'chunk_006','inputs':{'mesh':'mesh','glb':'glb'}}
        exported = {'faces':2,'geometry_preserved':True,'glb_sha256':'glb'}
        base = {'config':{'part':'chunk_006'},'inputs':{'mesh':'mesh'}}
        return state,actual,manifest,exported,base

    def test_changed_atomization_needs_explicit_opt_in(self):
        data = self.fixture()
        with self.assertRaises(ValueError):
            check_analysis_mapping(*data)
        self.assertTrue(check_analysis_mapping(*data,allow_repartition=True))

    def test_matching_face_counts_do_not_excuse_wrong_geometry_identity(self):
        data = self.fixture()
        data[2]['inputs']['mesh'] = 'other'
        with self.assertRaises(ValueError):
            check_analysis_mapping(*data,allow_repartition=True)

    def test_source_attribution_must_be_consistent(self):
        data = self.fixture()
        data[1]['face_labels'][1] = 1
        with self.assertRaises(ValueError):
            check_analysis_mapping(*data,allow_repartition=True)
