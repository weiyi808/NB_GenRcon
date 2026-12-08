import unittest

import numpy as np

from nb_code.texture_projection import color as color_module
from nb_code.texture_projection.color import (
    apply_affine_exposure,
    bilinear_sample,
    border_confidence,
    laplacian_sharpness_map,
)


class BilinearSampleTest(unittest.TestCase):
    def test_interpolates_rgb_pixel_coordinates_as_float(self):
        image = np.array(
            [[[0, 0, 0], [100, 0, 0]], [[0, 100, 0], [100, 100, 0]]],
            dtype=np.uint8,
        )

        sampled = bilinear_sample(image, np.array([[0.5, 0.5]]))

        np.testing.assert_allclose(sampled, [[50.0, 50.0, 0.0]])
        self.assertEqual(sampled.dtype, np.float32)

    def test_supports_grayscale_and_clamps_outside_edges(self):
        image = np.array([[0.0, 10.0], [20.0, 30.0]], dtype=np.float32)
        uv = np.array([[-2.0, -1.0], [4.0, 0.5], [0.5, 4.0]])

        sampled = bilinear_sample(image, uv)

        np.testing.assert_allclose(sampled, [0.0, 20.0, 25.0])

    def test_rejects_invalid_image_and_uv(self):
        with self.assertRaisesRegex(ValueError, "image"):
            bilinear_sample(np.ones(3), np.zeros((1, 2)))
        with self.assertRaisesRegex(ValueError, "nonempty"):
            bilinear_sample(np.empty((0, 2)), np.zeros((1, 2)))
        with self.assertRaisesRegex(ValueError, "shape"):
            bilinear_sample(np.ones((2, 2)), np.zeros((2, 3)))
        with self.assertRaisesRegex(ValueError, "finite"):
            bilinear_sample(np.ones((2, 2)), np.array([[np.nan, 0.0]]))

    def test_prepared_image_is_reusable_read_only_and_source_independent(self):
        source = np.array([[0, 10], [20, 30]], dtype=np.uint8)
        prepared = color_module.prepare_image(source)
        prepared_pixels = prepared.pixels

        self.assertEqual(prepared_pixels.dtype, np.float32)
        self.assertTrue(prepared_pixels.flags.owndata)
        self.assertFalse(prepared_pixels.flags.writeable)
        self.assertFalse(np.shares_memory(prepared_pixels, source))
        self.assertIs(color_module.prepare_image(prepared), prepared)
        source[:] = 255

        first = bilinear_sample(prepared, np.array([[0.5, 0.5]]))
        second = bilinear_sample(prepared, np.array([[1.0, 1.0]]))

        np.testing.assert_allclose(first, [15.0])
        np.testing.assert_allclose(second, [30.0])
        self.assertIs(prepared.pixels, prepared_pixels)
        with self.assertRaises(ValueError):
            prepared.pixels[0, 0] = 1.0


class LaplacianSharpnessMapTest(unittest.TestCase):
    def test_constant_grayscale_image_has_zero_sharpness(self):
        sharpness = laplacian_sharpness_map(np.full((5, 5), 7, dtype=np.uint8), 3)

        np.testing.assert_array_equal(sharpness, np.zeros((5, 5), dtype=np.float32))

    def test_rgb_edge_produces_finite_nonnegative_local_response(self):
        image = np.zeros((7, 7, 3), dtype=np.uint8)
        image[:, 3:, :] = 255

        sharpness = laplacian_sharpness_map(image, 3)

        self.assertEqual(sharpness.shape, image.shape[:2])
        self.assertEqual(sharpness.dtype, np.float32)
        self.assertTrue(np.isfinite(sharpness).all())
        self.assertTrue((sharpness >= 0).all())
        self.assertGreater(sharpness[:, 2:5].max(), 0.0)

    def test_rgb_conversion_weights_red_edge_more_than_blue_edge(self):
        red_edge = np.zeros((7, 7, 3), dtype=np.uint8)
        blue_edge = np.zeros((7, 7, 3), dtype=np.uint8)
        red_edge[:, 3:, 0] = 255
        blue_edge[:, 3:, 2] = 255

        red_energy = laplacian_sharpness_map(red_edge, 1).sum()
        blue_energy = laplacian_sharpness_map(blue_edge, 1).sum()

        self.assertGreater(red_energy, 5.0 * blue_energy)

    def test_rejects_invalid_images_and_kernel_sizes(self):
        with self.assertRaisesRegex(ValueError, "channels"):
            laplacian_sharpness_map(np.ones((2, 2, 2)), 3)
        with self.assertRaisesRegex(ValueError, "finite"):
            laplacian_sharpness_map(np.array([[np.inf]]), 1)
        for kernel_size in (0, 2, 1.5, True):
            with self.subTest(kernel_size=kernel_size):
                with self.assertRaisesRegex(ValueError, "odd positive integer"):
                    laplacian_sharpness_map(np.ones((3, 3)), kernel_size)


class BorderConfidenceTest(unittest.TestCase):
    def test_is_zero_at_or_outside_border_and_one_beyond_margin(self):
        uv = np.array(
            [[0.0, 5.0], [-1.0, 5.0], [9.0, 5.0], [5.0, 5.0], [1.0, 5.0]]
        )

        confidence = border_confidence(uv, width=10, height=10, margin_fraction=0.2)

        np.testing.assert_allclose(confidence, [0.0, 0.0, 0.0, 1.0, 5.0 / 9.0])
        self.assertEqual(confidence.dtype, np.float32)
        self.assertTrue(((confidence >= 0) & (confidence <= 1)).all())

    def test_zero_margin_keeps_border_zero_and_interior_one(self):
        confidence = border_confidence(
            np.array([[0.0, 1.0], [0.1, 1.0]]), 3, 3, margin_fraction=0.0
        )

        np.testing.assert_array_equal(confidence, [0.0, 1.0])

    def test_rejects_invalid_arguments(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            border_confidence(np.zeros((2, 3)), 10, 10, 0.1)
        with self.assertRaisesRegex(ValueError, "finite"):
            border_confidence(np.array([[np.inf, 0.0]]), 10, 10, 0.1)
        for width, height in ((0, 10), (10, -1), (2.5, 10), (True, 10)):
            with self.subTest(width=width, height=height):
                with self.assertRaisesRegex(ValueError, "positive integers"):
                    border_confidence(np.zeros((1, 2)), width, height, 0.1)
        for margin in (-0.1, 0.51, np.nan):
            with self.subTest(margin=margin):
                with self.assertRaisesRegex(ValueError, "margin_fraction"):
                    border_confidence(np.zeros((1, 2)), 10, 10, margin)


class ApplyAffineExposureTest(unittest.TestCase):
    def test_applies_per_channel_transform_and_clips_output(self):
        image = np.array([[[0.25, 0.5, 0.75]]], dtype=np.float32)

        adjusted = apply_affine_exposure(
            image,
            gains=[2.0, 1.0, 0.5],
            biases=[0.1, -0.1, 0.0],
        )

        np.testing.assert_allclose(adjusted, [[[0.6, 0.4, 0.375]]])
        self.assertEqual(adjusted.dtype, np.float32)

    def test_clips_gain_bias_and_output_to_configured_bounds(self):
        adjusted = apply_affine_exposure(
            np.array([[[0.8, 0.2]]]),
            gains=[9.0, 0.1],
            biases=[9.0, -9.0],
            gain_bounds=(0.75, 1.25),
            bias_bounds=(-0.1, 0.1),
            output_bounds=(0.2, 0.9),
        )

        np.testing.assert_allclose(adjusted, [[[0.9, 0.2]]])

    def test_supports_grayscale_with_one_channel_parameter(self):
        adjusted = apply_affine_exposure(
            np.array([[0.2, 0.4]]), gains=[1.5], biases=[0.1]
        )

        np.testing.assert_allclose(adjusted, [[0.4, 0.7]])

    def test_rejects_invalid_arguments(self):
        with self.assertRaisesRegex(ValueError, "channel"):
            apply_affine_exposure(np.ones((2, 2, 3)), [1.0], [0.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            apply_affine_exposure(np.ones((2, 2)), [np.nan], [0.0])
        with self.assertRaisesRegex(ValueError, "gain_bounds"):
            apply_affine_exposure(
                np.ones((2, 2)), [1.0], [0.0], gain_bounds=(2.0, 1.0)
            )
        with self.assertRaisesRegex(ValueError, "output_bounds"):
            apply_affine_exposure(
                np.ones((2, 2)), [1.0], [0.0], output_bounds=(1.0, 1.0)
            )


if __name__ == "__main__":
    unittest.main()
