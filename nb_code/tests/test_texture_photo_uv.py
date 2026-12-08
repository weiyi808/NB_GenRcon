import unittest
import numpy as np

from nb_code.texture_reliability.photo_uv import cropped_uv, projection_error, material_groups, offset_rgb


class PhotoUvTests(unittest.TestCase):
    def test_material_groups_split_same_camera_by_atomic_color(self):
        groups = material_groups(np.array([2,2,0]),np.array([0,1,2,1]),
            np.array([[0,0,0],[20,-10,0],[5,5,5]]))
        self.assertEqual(len(groups),3)
        np.testing.assert_array_equal(groups[(2,20,-10,0)],[1,3])
        np.testing.assert_array_equal(groups[(0,0,0,0)],[2])
        np.testing.assert_array_equal(np.sort(np.concatenate(list(groups.values()))),np.arange(4))

    def test_rgb_offset_saturates_without_uint8_wrap(self):
        image = np.array([[[250,5,100]]],np.uint8)
        np.testing.assert_array_equal(offset_rgb(image,[20,-10,1]),[[[255,0,101]]])

    def test_crop_mapping_preserves_source_pixel_centers(self):
        pixels = np.array([[10.,20.],[29.,39.],[15.25,26.75]])
        box = (8,18,32,42)
        uv = cropped_uv(pixels,box)
        recovered = np.column_stack([uv[:,0]*24-.5+8,(1-uv[:,1])*24-.5+18])
        np.testing.assert_allclose(recovered,pixels,atol=1e-5)

    def test_front_parallel_triangles_are_exact(self):
        tri = np.array([[[0,0,2],[1,0,2],[0,1,2]]],float)
        np.testing.assert_allclose(projection_error(tri,np.eye(4),np.eye(3)),0.,atol=1e-10)

    def test_large_depth_variation_is_rejected_by_error_guard(self):
        tri = np.array([[[0,0,1],[3,0,3],[0,3,3]]],float)
        self.assertGreater(projection_error(tri,np.eye(4),np.diag([1000,1000,1]))[0],10.)


if __name__ == '__main__':
    unittest.main()
