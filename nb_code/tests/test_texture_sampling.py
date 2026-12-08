import unittest
import numpy as np

from nb_code.texture_reliability.sampling import footprint_contamination


class SamplingTests(unittest.TestCase):
    def test_pixel_center_uses_only_nonzero_weight_tap(self):
        image = np.array([[1,0],[0,0]])
        result = footprint_contamination(image,np.array([[.25,.75]]),np.array([1]))
        self.assertAlmostEqual(result['foreign_weight'][0],0.)

    def test_bilinear_center_reports_three_foreign_taps(self):
        image = np.array([[1,0],[0,0]])
        result = footprint_contamination(image,np.array([[.5,.5]]),np.array([1]))
        self.assertAlmostEqual(result['foreign_weight'][0],.75)

    def test_prior_boundary_is_counted_too(self):
        image = np.array([[1,0],[0,0]])
        result = footprint_contamination(image,np.array([[.5,.5]]),np.array([0]))
        self.assertAlmostEqual(result['foreign_weight'][0],.25)


if __name__ == '__main__':
    unittest.main()
