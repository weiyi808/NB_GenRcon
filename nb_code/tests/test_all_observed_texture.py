import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from nb_code.all_observed_texture import choose_observed_labels, load_reference, write_selection
from nb_code.texture_reliability.protocol_v2 import fingerprint, hash_file


class AllObservedSelectionTests(unittest.TestCase):
    def test_cache_must_cover_exact_frozen_camera_pool_and_dimensions(self):
        from nb_code.all_observed_texture import validate_cache_pool
        state = dict(camera_ids=np.array([0, 1]), view_quality=np.ones((2, 3)))
        feasible = np.ones((3, 3), bool)
        validate_cache_pool(state, feasible, [0, 1])
        with self.assertRaises(ValueError):
            validate_cache_pool(state, feasible, [0, 1, 2])
        for ids in [np.array([0, 0]), np.array([0., 1.])]:
            with self.assertRaises(ValueError):
                validate_cache_pool({**state, 'camera_ids':ids}, feasible, [0, 1])
        with self.assertRaises(ValueError):
            validate_cache_pool(state, np.ones((3, 4), bool), [0, 1])

    def test_selects_all_supported_atoms_without_text_or_gain_gate(self):
        feasible = np.array([[1, 1, 1], [1, 0, 1], [1, 0, 0]], bool)
        quality = np.array([[.9, 1., 0.], [.2, 0., 0.]])
        np.testing.assert_array_equal(choose_observed_labels(feasible, quality), [1, 2, 0])

    def test_ties_are_deterministic_and_rejected_pairs_try_next_camera(self):
        feasible = np.ones((2, 3), bool)
        quality = np.ones((2, 2))
        np.testing.assert_array_equal(choose_observed_labels(feasible, quality), [1, 1])
        excluded = np.array([[0, 1, 0], [0, 1, 1]], bool)
        np.testing.assert_array_equal(choose_observed_labels(feasible, quality, excluded), [2, 0])
        np.testing.assert_array_equal(feasible, np.ones((2, 3), bool))

    def test_invalid_shape_nonfinite_or_missing_prior_are_rejected(self):
        f = np.ones((2, 3), bool)
        for quality in [np.zeros((2, 3)), np.full((2, 2), np.nan)]:
            with self.assertRaises(ValueError):
                choose_observed_labels(f, quality)
        with self.assertRaises(ValueError):
            choose_observed_labels(f.astype(int), np.ones((2, 2)))
        bad = f.copy()
        bad[0, 0] = False
        with self.assertRaises(ValueError):
            choose_observed_labels(bad, np.ones((2, 2)))
        with self.assertRaises(ValueError):
            choose_observed_labels(f, np.ones((2, 2)), np.zeros((2, 2), bool))

    def test_reuses_prepolicy_feasibility_and_verifies_reference_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, ref = root/'evidence', root/'selection'
            base.mkdir()
            ref.mkdir()
            state = dict(face_atom=np.array([0, 1]), camera_ids=np.array([0, 1]),
                         sample_offsets=np.array([0, 1]), sample_atoms=np.array([0, 1]),
                         atom_area=np.array([1., 2.]), labels=np.zeros(2, np.int32),
                         feasible=np.ones((2, 3), bool), view_quality=np.array([[1., 0.], [0., 1.]]))
            np.savez_compressed(base/'regions_and_decisions.npz', **state)
            base_report = dict(inputs={}, config={'visibility_mode':'ray'},
                               artifacts={'regions_and_decisions.npz':hash_file(base/'regions_and_decisions.npz')})
            base_report['fingerprint'] = fingerprint({k:base_report[k] for k in ['inputs', 'config']})
            (base/'report.json').write_text(json.dumps(base_report))
            state['feasible'][:, 1:] = False
            np.savez_compressed(ref/'regions_and_decisions.npz', **state)
            ref_report = dict(base=str(base), artifacts={
                'regions_and_decisions.npz':hash_file(ref/'regions_and_decisions.npz')})
            (ref/'report.json').write_text(json.dumps(ref_report))
            report, loaded, feasible = load_reference(ref)
            selected = root/'all'
            write_selection(selected, report, loaded, feasible, np.zeros_like(feasible), {})
            with np.load(selected/'regions_and_decisions.npz') as result:
                np.testing.assert_array_equal(result['labels'], [1, 2])
                np.testing.assert_array_equal(result['atom_color_offsets'], np.zeros((2, 3)))
            with self.assertRaises(FileExistsError):
                write_selection(selected, report, loaded, feasible, np.zeros_like(feasible), {})
            (ref/'regions_and_decisions.npz').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                load_reference(ref)


if __name__ == '__main__':
    unittest.main()
