import unittest

import numpy as np

from nb_code.texture_projection import scoring as scoring_module
from nb_code.texture_projection.scoring import face_scores, select_topk


class FaceScoresTest(unittest.TestCase):
    def test_combines_visibility_and_quality_terms(self):
        scores = face_scores(
            np.array([True, True, False]),
            np.array([100.0, 25.0, 100.0]),
            np.array([1.0, 0.5, 1.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        np.testing.assert_allclose(scores, [10.0, 1.25, 0.0])
        self.assertEqual(scores.dtype, np.float32)

    def test_clamps_negative_terms_and_replaces_nonfinite_outputs(self):
        scores = face_scores(
            np.ones(5, dtype=bool),
            np.array([-1.0, np.nan, np.inf, 4.0, 4.0]),
            np.array([1.0, 1.0, 1.0, -1.0, 1.0]),
            np.array([1.0, 1.0, 1.0, 1.0, -np.inf]),
            np.array([1.0, 1.0, 1.0, 1.0, 2.0]),
        )

        np.testing.assert_array_equal(scores, np.zeros(5, dtype=np.float32))

    def test_rejects_accidental_column_vector_broadcasting(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            face_scores(
                np.ones((3, 1), dtype=bool),
                np.ones(3),
                np.ones(3),
                np.ones(3),
                np.ones(3),
            )

    def test_rejects_different_one_dimensional_shapes(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            face_scores(np.ones(2), np.ones(3), np.ones(2), np.ones(2), np.ones(2))

    def test_accepts_consistent_zero_length_inputs(self):
        scores = face_scores(*(np.empty(0) for _ in range(5)))

        self.assertEqual(scores.shape, (0,))
        self.assertEqual(scores.dtype, np.float32)


class SelectTopKTest(unittest.TestCase):
    def test_normalizes_only_positive_finite_scores(self):
        ids, weights = select_topk(
            np.array([[1.0, 3.0, 0.0, np.nan, np.inf, -2.0]]),
            k=4,
        )

        np.testing.assert_array_equal(ids, [[1, 0, -1, -1]])
        np.testing.assert_allclose(weights, [[0.75, 0.25, 0.0, 0.0]])
        self.assertEqual(ids.dtype, np.int32)
        self.assertEqual(weights.dtype, np.float32)

    def test_all_zero_row_uses_invalid_ids_and_zero_weights(self):
        ids, weights = select_topk(np.zeros((1, 3)), k=2)

        np.testing.assert_array_equal(ids, [[-1, -1]])
        np.testing.assert_array_equal(weights, [[0.0, 0.0]])

    def test_k_greater_than_camera_count_returns_each_camera_slot(self):
        ids, weights = select_topk(np.array([[2.0, 1.0]]), k=5)

        self.assertEqual(ids.shape, (1, 2))
        np.testing.assert_array_equal(ids, [[0, 1]])
        np.testing.assert_allclose(weights, [[2.0 / 3.0, 1.0 / 3.0]])

    def test_ties_are_resolved_by_ascending_camera_id(self):
        ids, _ = select_topk(np.array([[4.0, 4.0, 4.0]]), k=2)

        np.testing.assert_array_equal(ids, [[0, 1]])

    def test_normalizes_extremely_large_finite_scores_without_overflow(self):
        ids, weights = select_topk(np.array([[1.0e308, 1.0e308]]), k=2)

        np.testing.assert_array_equal(ids, [[0, 1]])
        np.testing.assert_allclose(weights, [[0.5, 0.5]])

    def test_rejects_invalid_shape_and_k(self):
        with self.assertRaisesRegex(ValueError, "faces, cameras"):
            select_topk(np.ones(3), k=1)
        with self.assertRaisesRegex(ValueError, "camera"):
            select_topk(np.empty((2, 0)), k=1)
        for invalid_k in (0, -1, 1.5, True):
            with self.subTest(k=invalid_k):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    select_topk(np.ones((1, 2)), k=invalid_k)


class IncrementalTopKTest(unittest.TestCase):
    def test_matches_batch_selection_across_ties_and_invalid_scores(self):
        scores = np.array(
            [
                [5.0, 5.0, np.nan, 2.0],
                [0.0, np.inf, -1.0, 3.0],
                [1.0, 4.0, 4.0, 4.0],
            ]
        )
        expected_ids, expected_weights = select_topk(scores, k=3)
        state = scoring_module.IncrementalTopK(face_count=3, k=3)

        for camera_id in (3, 1, 0, 2):
            state.update(camera_id, scores[:, camera_id])
        ids, weights = state.finalize()

        np.testing.assert_array_equal(ids, expected_ids)
        np.testing.assert_allclose(weights, expected_weights)
        self.assertEqual(state.scores.shape, (3, 3))
        self.assertEqual(state.scores.dtype, np.float32)
        self.assertEqual(state.camera_ids.dtype, np.int32)

    def test_rejects_invalid_constructor_and_update_arguments(self):
        for face_count, k in ((-1, 2), (2, 0), (2.5, 2), (2, True)):
            with self.subTest(face_count=face_count, k=k):
                with self.assertRaises(ValueError):
                    scoring_module.IncrementalTopK(face_count, k)

        state = scoring_module.IncrementalTopK(2, 1)
        with self.assertRaisesRegex(ValueError, "camera_id"):
            state.update(-1, [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "shape"):
            state.update(0, [[1.0], [2.0]])

    def test_zero_face_state_finalizes_with_invalid_empty_rows(self):
        state = scoring_module.IncrementalTopK(0, 2)
        state.update(0, np.empty(0))

        ids, weights = state.finalize()

        self.assertEqual(ids.shape, (0, 2))
        self.assertEqual(weights.shape, (0, 2))

    def test_duplicate_camera_updates_are_rejected_without_state_mutation(self):
        first_scores = np.array([2.0, 4.0, 6.0])
        duplicate_scores = {
            "higher": np.array([20.0, 40.0, 60.0]),
            "lower": np.array([1.0, 2.0, 3.0]),
            "equal": first_scores.copy(),
            "invalid_nonpositive": np.array([np.nan, np.inf, -1.0]),
            "malformed": np.array([[1.0], [2.0], [3.0]]),
        }

        for name, second_scores in duplicate_scores.items():
            with self.subTest(name=name):
                state = scoring_module.IncrementalTopK(3, 2)
                state.update(7, first_scores)
                scores_before = state.scores.copy()
                ids_before = state.camera_ids.copy()
                final_before = tuple(value.copy() for value in state.finalize())

                with self.assertRaisesRegex(ValueError, "already processed"):
                    state.update(7, second_scores)

                np.testing.assert_array_equal(state.scores, scores_before)
                np.testing.assert_array_equal(state.camera_ids, ids_before)
                ids_after, weights_after = state.finalize()
                np.testing.assert_array_equal(ids_after, final_before[0])
                np.testing.assert_array_equal(weights_after, final_before[1])

    def test_rejects_finite_scores_outside_float32_range_before_narrowing(self):
        float32_max = np.float64(np.finfo(np.float32).max)
        out_of_range_values = (
            np.nextafter(float32_max, np.inf),
            np.nextafter(-float32_max, -np.inf),
        )

        for camera_id, value in enumerate(out_of_range_values):
            with self.subTest(value=value):
                state = scoring_module.IncrementalTopK(2, 1)
                with self.assertRaisesRegex(ValueError, "float32.*range"):
                    state.update(camera_id, np.array([value, 1.0]))

                state.update(camera_id, np.array([2.0, 1.0]))
                np.testing.assert_array_equal(
                    state.camera_ids,
                    [[camera_id], [camera_id]],
                )


if __name__ == "__main__":
    unittest.main()
