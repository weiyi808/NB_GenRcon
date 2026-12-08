import unittest
from types import SimpleNamespace

import numpy as np

from nb_code.texture_projection.atlas_baker import BakedAtlas
from nb_code.texture_projection.texture_refinement import (
    refine_observation_high_frequency,
)


class ObservationHighFrequencyRefinementTests(unittest.TestCase):
    @staticmethod
    def _fixture(
        original_rgb,
        projected_rgb,
        projected_mask,
        *,
        confidence=None,
        source_camera=None,
    ):
        original_rgb = np.asarray(original_rgb, dtype=np.uint8)
        projected_rgb = np.asarray(projected_rgb, dtype=np.uint8)
        projected_mask = np.asarray(projected_mask, dtype=bool)
        shape = projected_mask.shape
        original = np.empty(shape + (4,), dtype=np.uint8)
        original[..., :3] = original_rgb
        original[..., 3] = 211
        projected = original.copy()
        projected[projected_mask, :3] = projected_rgb[projected_mask]
        if confidence is None:
            confidence = projected_mask.astype(np.float32)
        if source_camera is None:
            source_camera = np.where(projected_mask, 4, -1).astype(np.int32)
        baked = BakedAtlas(
            projected,
            projected_mask.copy(),
            np.asarray(source_camera, dtype=np.int32),
            np.asarray(confidence, dtype=np.float32),
        )
        return original, baked

    def test_returns_owned_readonly_arrays_without_mutating_inputs(self):
        mask = np.ones((5, 5), dtype=bool)
        original, baked = self._fixture(
            np.full((5, 5, 3), 100, dtype=np.uint8),
            np.full((5, 5, 3), 140, dtype=np.uint8),
            mask,
        )
        original_snapshot = original.copy()

        result = refine_observation_high_frequency(
            original,
            baked,
            lowpass_sigma=1.0,
            strength=1.0,
        )

        self.assertEqual(result.atlas_rgba.dtype, np.uint8)
        self.assertEqual(result.alpha.dtype, np.float32)
        self.assertEqual(result.high_frequency_rgb.dtype, np.float32)
        for array in (
            result.atlas_rgba,
            result.alpha,
            result.high_frequency_rgb,
        ):
            self.assertTrue(array.flags.owndata)
            self.assertFalse(array.flags.writeable)
        np.testing.assert_array_equal(original, original_snapshot)
        np.testing.assert_array_equal(baked.atlas_rgba[mask, :3], 140)

    def test_rejects_invalid_inputs_and_controls(self):
        mask = np.ones((3, 3), dtype=bool)
        original, baked = self._fixture(
            np.full((3, 3, 3), 100, dtype=np.uint8),
            np.full((3, 3, 3), 120, dtype=np.uint8),
            mask,
        )
        cases = (
            (original.astype(np.float32), baked, 1.0, 1.0, "uint8"),
            (original[:2], baked, 1.0, 1.0, "shape"),
            (original, SimpleNamespace(), 1.0, 1.0, "BakedAtlas"),
            (original, baked, 0.0, 1.0, "lowpass_sigma"),
            (original, baked, np.nan, 1.0, "lowpass_sigma"),
            (original, baked, 1.0, -0.1, "strength"),
            (original, baked, 1.0, 2.1, "strength"),
        )
        for atlas, baked_value, sigma, strength, message in cases:
            with self.subTest(message=message, sigma=sigma, strength=strength):
                with self.assertRaisesRegex(ValueError, message):
                    refine_observation_high_frequency(
                        atlas,
                        baked_value,
                        lowpass_sigma=sigma,
                        strength=strength,
                    )

    def test_constant_observation_offset_is_removed(self):
        mask = np.ones((9, 9), dtype=bool)
        original, baked = self._fixture(
            np.full((9, 9, 3), 100, dtype=np.uint8),
            np.full((9, 9, 3), 140, dtype=np.uint8),
            mask,
        )

        result = refine_observation_high_frequency(
            original, baked, lowpass_sigma=1.5, strength=1.0
        )

        np.testing.assert_array_equal(result.atlas_rgba, original)
        self.assertAlmostEqual(result.max_absolute_residual, 0.0, places=6)
        self.assertEqual(result.changed_texel_count, 0)

    def test_text_like_impulse_is_retained(self):
        mask = np.ones((9, 9), dtype=bool)
        base = np.full((9, 9, 3), 100, dtype=np.uint8)
        observed = base.copy()
        observed[4, 4] = 220
        original, baked = self._fixture(base, observed, mask)

        result = refine_observation_high_frequency(
            original, baked, lowpass_sigma=1.0, strength=1.0
        )

        self.assertGreater(int(result.atlas_rgba[4, 4, 0]), 150)
        self.assertGreater(float(result.high_frequency_rgb[4, 4, 0]), 0.2)
        self.assertGreater(result.changed_texel_count, 0)
        self.assertGreater(result.max_absolute_residual, 0.2)

    def test_fallback_texels_and_alpha_channel_remain_exact_original(self):
        mask = np.zeros((7, 7), dtype=bool)
        mask[2:5, 2:5] = True
        base = np.full((7, 7, 3), 90, dtype=np.uint8)
        observed = np.full((7, 7, 3), 160, dtype=np.uint8)
        observed[3, 3] = 240
        original, baked = self._fixture(base, observed, mask)

        result = refine_observation_high_frequency(
            original, baked, lowpass_sigma=1.0, strength=1.0
        )

        np.testing.assert_array_equal(
            result.atlas_rgba[~mask], original[~mask]
        )
        np.testing.assert_array_equal(
            result.atlas_rgba[..., 3], original[..., 3]
        )
        np.testing.assert_array_equal(result.alpha[~mask], 0.0)
        np.testing.assert_array_equal(result.high_frequency_rgb[~mask], 0.0)

    def test_zero_strength_returns_original(self):
        mask = np.ones((5, 5), dtype=bool)
        base = np.full((5, 5, 3), 100, dtype=np.uint8)
        observed = base.copy()
        observed[2, 2] = 230
        original, baked = self._fixture(base, observed, mask)

        result = refine_observation_high_frequency(
            original, baked, lowpass_sigma=1.0, strength=0.0
        )

        np.testing.assert_array_equal(result.atlas_rgba, original)
        self.assertGreater(float(result.alpha.max()), 0.0)
        self.assertLessEqual(float(result.alpha.max()), 1.0)
        self.assertEqual(result.changed_texel_count, 0)

    def test_degenerate_camera_confidence_uses_unit_alpha(self):
        mask = np.ones((5, 5), dtype=bool)
        base = np.full((5, 5, 3), 100, dtype=np.uint8)
        observed = base.copy()
        observed[2, 2] = 230
        original, baked = self._fixture(
            base,
            observed,
            mask,
            confidence=np.full((5, 5), 3.5, dtype=np.float32),
        )

        result = refine_observation_high_frequency(
            original, baked, lowpass_sigma=1.0, strength=1.0
        )

        self.assertAlmostEqual(float(result.alpha[2, 2]), 1.0)
        self.assertGreater(int(result.atlas_rgba[2, 2, 0]), 150)

    def test_alpha_feather_stays_inside_projected_support(self):
        mask = np.zeros((9, 9), dtype=bool)
        mask[2:7, 2:7] = True
        base = np.full((9, 9, 3), 100, dtype=np.uint8)
        observed = base.copy()
        observed[4, 4] = 230
        original, baked = self._fixture(base, observed, mask)

        result = refine_observation_high_frequency(
            original, baked, lowpass_sigma=2.0, strength=1.0
        )

        self.assertAlmostEqual(float(result.alpha[2, 2]), 0.5)
        self.assertAlmostEqual(float(result.alpha[4, 4]), 1.0)
        np.testing.assert_array_equal(result.alpha[~mask], 0.0)

    def test_lowpass_does_not_cross_invalid_uv_gap(self):
        mask = np.ones((9, 9), dtype=bool)
        mask[:, 4] = False
        base = np.full((9, 9, 3), 100, dtype=np.uint8)
        observed = base.copy()
        observed[:, :4] = 140
        observed[:, 5:] = 60
        original, baked = self._fixture(base, observed, mask)

        result = refine_observation_high_frequency(
            original, baked, lowpass_sigma=2.0, strength=1.0
        )

        np.testing.assert_array_equal(result.atlas_rgba, original)
        self.assertAlmostEqual(result.max_absolute_residual, 0.0, places=6)

    def test_lowpass_does_not_cross_source_camera_boundary(self):
        mask = np.ones((9, 8), dtype=bool)
        base = np.full((9, 8, 3), 100, dtype=np.uint8)
        observed = base.copy()
        observed[:, :4] = 140
        observed[:, 4:] = 60
        source = np.empty((9, 8), dtype=np.int32)
        source[:, :4] = 2
        source[:, 4:] = 7
        original, baked = self._fixture(
            base, observed, mask, source_camera=source
        )

        result = refine_observation_high_frequency(
            original, baked, lowpass_sigma=2.0, strength=1.0
        )

        np.testing.assert_array_equal(result.atlas_rgba, original)
        self.assertAlmostEqual(result.max_absolute_residual, 0.0, places=6)

    def test_strength_is_separate_from_bounded_alpha(self):
        mask = np.ones((7, 7), dtype=bool)
        base = np.full((7, 7, 3), 100, dtype=np.uint8)
        observed = base.copy()
        observed[3, 3] = 180
        original, baked = self._fixture(base, observed, mask)

        result = refine_observation_high_frequency(
            original, baked, lowpass_sigma=1.0, strength=2.0
        )

        self.assertLessEqual(float(result.alpha.max()), 1.0)
        self.assertAlmostEqual(float(result.alpha[3, 3]), 1.0)


if __name__ == "__main__":
    unittest.main()
