import unittest
import numpy as np

from nb_code.texture_reliability.real_tracks import partition_views, compare_candidates


class TrackTests(unittest.TestCase):
    def test_partition_is_disjoint(self):
        train, test = partition_views(list(range(24)))
        self.assertFalse(set(train) & set(test))
        self.assertEqual(len(test), 6)

    def test_selection_cannot_depend_on_heldout_rgb(self):
        colors = np.random.default_rng(1).random((3, 20, 3))
        gradients = np.random.default_rng(2).random((3, 20))
        valid = np.ones((3, 20), bool)
        a = compare_candidates(colors, gradients, valid, np.zeros((20,3)), .5, 1.)
        b = compare_candidates(colors, gradients, valid, np.ones((20,3)), .5, 1.)
        for method in a:
            np.testing.assert_array_equal(a[method]['selected_points'], b[method]['selected_points'])
            np.testing.assert_array_equal(a[method]['selected_sources'], b[method]['selected_sources'])
            self.assertEqual(a[method]['accepted_points'], 10)


if __name__ == '__main__':
    unittest.main()
