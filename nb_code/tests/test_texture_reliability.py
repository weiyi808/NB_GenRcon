import unittest
import warnings

import numpy as np

from nb_code.texture_reliability.geometry import look_at, perturb, project, validate_pose, normalize_text_pose
from nb_code.texture_reliability.synthetic import make_fixture, render
from nb_code.texture_reliability.policies import observations, choose_sources
from nb_code.texture_reliability.evaluation import decision_gate, edit_distance, OCR, replacement_statistics


class ReliabilityTests(unittest.TestCase):
    def test_only_text_serialization_roundoff_is_normalized(self):
        pose = look_at([1., 0., 3.])
        pose[:3,:3] *= 1.000001
        validate_pose(normalize_text_pose(pose))
        pose[:3,:3] *= 2
        with self.assertRaises(ValueError):
            normalize_text_pose(pose)

    def test_se3_and_measured_pixel_error(self):
        fixture = make_fixture(0, 64)
        points = fixture.points()[::32]
        pose = fixture.poses[0]
        changed = perturb(pose, points, fixture.intrinsics, 2., 17)
        validate_pose(changed)
        a, _ = project(points, pose, fixture.intrinsics)
        b, _ = project(points, changed, fixture.intrinsics)
        self.assertAlmostEqual(float(np.sqrt(np.mean(np.sum((a-b)**2, 1)))), 2., places=5)
        scaled = pose.copy()
        scaled[:3, :3] *= 3
        with self.assertRaises(ValueError):
            validate_pose(scaled)

    def test_renderer_and_zero_coverage_preserve_prior(self):
        fixture = make_fixture(1, 64)
        frames = [render(fixture, p)[0] for p in fixture.poses[:2]]
        self.assertGreater((render(fixture, fixture.poses[0])[1] > 0).sum(), 0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            data = observations(fixture, frames, fixture.poses[:2], 1.)
        result, support, _ = choose_sources(fixture, data, 'uncertainty', 0.)
        np.testing.assert_array_equal(result, fixture.prior)
        self.assertFalse(support.any())
        self.assertTrue(set(np.unique(data['state'])).issubset({0, 1, 2}))

    def test_scene_paired_gate_requires_real_data_and_strong_baselines(self):
        records = []
        for scene in range(3):
            for level in (0., 1., 2.):
                for method in ('hard_tuned', 'risk_graph'):
                    better = method == 'risk_graph'
                    records.append(dict(scene=scene, split='test', kind='mixed', seed=0,
                        pixel_rms=level, requested_coverage=.5, method=method,
                        metrics=dict(coverage=.5, cer=.1 if better else .3, reference_cer=0.,
                                     wrong_surface_fraction=.01 if better else .1,
                                     heldout_text_mae=.02 if better else .05)))
        pilot = decision_gate(records)
        self.assertFalse(pilot['network_training_allowed'])
        self.assertTrue(pilot['mechanism_gate_passed'])
        self.assertLess(pilot['comparisons']['cer']['ci95'][1], 0)
        passed = decision_gate(records, complete_baselines=True, real_data_complete=True)
        self.assertTrue(passed['network_training_allowed'])
        for row in records:
            if row['method'] == 'risk_graph':
                row['metrics']['coverage'] = .1
        unmatched = decision_gate(records, complete_baselines=True, real_data_complete=True)
        self.assertFalse(unmatched['mechanism_gate_passed'])

    def test_cer_is_edit_distance_not_image_error(self):
        self.assertEqual(edit_distance('ROOM123', 'ROM128'), 2)

    def test_known_crop_uses_recognizer_not_text_detector(self):
        ocr = OCR(enabled=False)
        def engine(image, **kwargs):
            self.assertFalse(kwargs['use_det'])
            return [['ROOM 109', .95]], [0.01]
        ocr.engine = engine
        self.assertEqual(ocr.read(np.ones((20,80,3))), 'ROOM 109')

    def test_replacement_improvement_is_relative_to_prior(self):
        truth = np.zeros((2,2,3))
        prior = np.full_like(truth, .5)
        output = prior.copy()
        output[0,0] = 0
        output[0,1] = 1
        support = np.array([[True,True],[False,False]])
        result = replacement_statistics(output,prior,truth,support,support)
        self.assertEqual(result['accepted_improved_fraction'], .5)
        self.assertEqual(result['accepted_worsened_fraction'], .5)
        self.assertEqual(result['text_coverage'], 1.)


if __name__ == '__main__':
    unittest.main()
