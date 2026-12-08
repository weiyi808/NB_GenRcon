import unittest
from unittest import mock

import numpy as np
import torch

from nb_code.texture_projection.rasterizer import (
    RasterizerContext,
    _merge_face_id_chunk,
    _referenced_depth_bounds,
    create_rasterizer_context,
    rasterize_visible_faces,
)


CUDA_AVAILABLE = torch.cuda.is_available()


class RasterizerValidationTest(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array(
            [[-0.5, -0.5, 2.0], [0.5, -0.5, 2.0], [0.0, 0.5, 2.0]],
            dtype=np.float32,
        )
        self.faces = np.array([[0, 1, 2]], dtype=np.int32)
        self.intrinsics = np.array(
            [[48.0, 0.0, 32.0], [0.0, 48.0, 32.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

    def _call(self, **overrides):
        arguments = {
            "vertices_camera": self.vertices,
            "faces": self.faces,
            "intrinsics_pixels": self.intrinsics,
            "resolution": (64, 64),
            "device": "cpu",
        }
        arguments.update(overrides)
        return rasterize_visible_faces(**arguments)

    def test_rejects_invalid_vertex_shape(self):
        with self.assertRaisesRegex(ValueError, "vertices_camera.*shape"):
            self._call(vertices_camera=np.zeros((3, 2)))

    def test_rejects_invalid_face_shape(self):
        with self.assertRaisesRegex(ValueError, "faces.*shape"):
            self._call(faces=np.zeros((1, 4), dtype=np.int32))

    def test_rejects_fractional_and_out_of_range_face_indices(self):
        for faces in (
            np.array([[0.0, 1.5, 2.0]]),
            np.array([[-1, 1, 2]]),
            np.array([[0, 1, 3]]),
        ):
            with self.subTest(faces=faces.tolist()):
                with self.assertRaisesRegex(ValueError, "faces.*indices"):
                    self._call(faces=faces)

    def test_rejects_invalid_resolution(self):
        for resolution in ((64,), (0, 64), (64, -1), (64.5, 64)):
            with self.subTest(resolution=resolution):
                with self.assertRaisesRegex(ValueError, "resolution"):
                    self._call(resolution=resolution)

    def test_rejects_invalid_intrinsics(self):
        invalid_intrinsics = (
            np.eye(2),
            np.array([[np.nan, 0, 0], [0, 1, 0], [0, 0, 1]]),
        )
        for intrinsics in invalid_intrinsics:
            with self.subTest(shape=intrinsics.shape):
                with self.assertRaisesRegex(ValueError, "intrinsics_pixels"):
                    self._call(intrinsics_pixels=intrinsics)

    def test_rejects_scene_without_positive_finite_depth(self):
        vertices = self.vertices.copy()
        vertices[:, 2] = [0.0, -1.0, np.nan]
        with self.assertRaisesRegex(ValueError, "positive finite depth"):
            self._call(vertices_camera=vertices)

    def test_empty_faces_return_empty_visibility_before_depth_or_cuda_checks(self):
        visible, face_ids = self._call(
            vertices_camera=np.empty((0, 3), dtype=np.float32),
            faces=np.empty((0, 3), dtype=np.int32),
            return_face_ids=True,
        )

        self.assertEqual(visible.dtype, np.bool_)
        self.assertEqual(visible.shape, (0,))
        self.assertEqual(face_ids.dtype, np.int32)
        self.assertTrue(np.all(face_ids == -1))

    def test_empty_vertices_are_rejected_when_faces_are_nonempty(self):
        with self.assertRaisesRegex(ValueError, "faces.*indices"):
            self._call(vertices_camera=np.empty((0, 3), dtype=np.float32))

    def test_rejects_unsafe_chunk_size(self):
        for value in (0, -1, 2**24, 1.5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "max_faces_per_pass"):
                    self._call(max_faces_per_pass=value)

    def test_explicit_planes_still_reject_nonfinite_vertices(self):
        vertices = self.vertices.copy()
        vertices[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "vertices_camera.*finite"):
            self._call(vertices_camera=vertices, near=1.0, far=10.0)

    def test_direct_context_construction_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "create_rasterizer_context"):
            RasterizerContext(context=object(), device=torch.device("cuda", 0))


class FaceIdChunkMergeTest(unittest.TestCase):
    def test_global_offset_above_float_face_id_limit_remains_exact(self):
        output_depth = torch.full((1, 2), torch.inf)
        output_ids = torch.full((1, 2), -1, dtype=torch.int64)
        local_depth = torch.tensor([[0.25, 0.5]], dtype=torch.float32)
        local_ids = torch.tensor([[0, -1]], dtype=torch.int64)
        offset = 2**24 + 7

        _merge_face_id_chunk(
            output_depth, output_ids, local_depth, local_ids, offset
        )

        self.assertEqual(output_ids[0, 0].item(), offset)
        self.assertEqual(output_ids[0, 1].item(), -1)
        self.assertEqual(output_depth[0, 0].item(), 0.25)

    def test_referenced_depth_reduction_bounds_each_face_gather(self):
        vertices = torch.tensor(
            [[0.0, 0.0, depth] for depth in range(1, 13)],
            dtype=torch.float32,
        )
        faces = torch.arange(12, dtype=torch.int32).reshape(4, 3)
        original_index_select = torch.Tensor.index_select

        def bounded_index_select(tensor, dimension, index):
            self.assertLessEqual(index.numel(), 6)
            return original_index_select(tensor, dimension, index)

        with mock.patch.object(
            torch.Tensor, "index_select", bounded_index_select
        ):
            bounds = _referenced_depth_bounds(
                vertices, faces, max_faces_per_pass=2
            )

        self.assertEqual(bounds, (1.0, 12.0))

    def test_numpy_referenced_depth_reduction_bounds_each_face_gather(self):
        vertices = np.asarray(
            [[0.0, 0.0, depth] for depth in range(1, 13)],
            dtype=np.float32,
        )
        faces = np.arange(12, dtype=np.int32).reshape(4, 3)
        original_take = np.take

        def bounded_take(array, indices, *args, **kwargs):
            self.assertLessEqual(np.asarray(indices).size, 6)
            return original_take(array, indices, *args, **kwargs)

        with mock.patch(
            "nb_code.texture_projection.rasterizer.np.take",
            side_effect=bounded_take,
        ):
            bounds = _referenced_depth_bounds(
                vertices, faces, max_faces_per_pass=2
            )

        self.assertEqual(bounds, (1.0, 12.0))


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class RasterizerCudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = create_rasterizer_context("cuda")
        cls.intrinsics = np.array(
            [[48.0, 0.0, 32.0], [0.0, 48.0, 32.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

    def test_near_overlapping_triangle_hides_far_triangle(self):
        vertices = np.array(
            [
                [-0.8, -0.8, 2.0],
                [0.8, -0.8, 2.0],
                [0.0, 0.8, 2.0],
                [-1.6, -1.6, 4.0],
                [1.6, -1.6, 4.0],
                [0.0, 1.6, 4.0],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)

        visible = rasterize_visible_faces(
            vertices,
            faces,
            self.intrinsics,
            resolution=(64, 64),
            context=self.context,
        )

        np.testing.assert_array_equal(visible, [True, False])

    def test_face_id_image_uses_minus_one_background_and_near_id(self):
        vertices = np.array(
            [
                [-0.8, -0.8, 2.0],
                [0.8, -0.8, 2.0],
                [0.0, 0.8, 2.0],
                [-1.6, -1.6, 4.0],
                [1.6, -1.6, 4.0],
                [0.0, 1.6, 4.0],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)

        visible, face_ids = rasterize_visible_faces(
            vertices,
            faces,
            self.intrinsics,
            resolution=(64, 64),
            context=self.context,
            return_face_ids=True,
        )

        self.assertEqual(face_ids.dtype, np.int32)
        self.assertEqual(face_ids.shape, (64, 64))
        self.assertEqual(face_ids[32, 32], 0)
        self.assertEqual(face_ids[0, 0], -1)
        self.assertNotIn(1, face_ids)
        np.testing.assert_array_equal(visible, [True, False])

    def test_non_overlapping_triangles_are_both_visible(self):
        vertices = np.array(
            [
                [-1.1, -0.4, 2.0],
                [-0.3, -0.4, 2.0],
                [-0.7, 0.4, 2.0],
                [0.3, -0.4, 2.0],
                [1.1, -0.4, 2.0],
                [0.7, 0.4, 2.0],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)

        visible = rasterize_visible_faces(
            vertices,
            faces,
            self.intrinsics,
            resolution=(64, 64),
            context=self.context,
        )

        np.testing.assert_array_equal(visible, [True, True])

    def test_face_id_image_has_opencv_top_down_y_orientation(self):
        vertices = np.array(
            [[-0.4, -1.0, 2.0], [0.4, -1.0, 2.0], [0.0, -0.2, 2.0]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2]], dtype=np.int32)

        _, face_ids = rasterize_visible_faces(
            torch.from_numpy(vertices),
            torch.from_numpy(faces),
            torch.from_numpy(self.intrinsics),
            resolution=(64, 64),
            context=self.context,
            return_face_ids=True,
        )

        rows = np.flatnonzero(np.any(face_ids == 0, axis=1))
        self.assertLess(rows.mean(), 32.0)

    def test_two_overlapping_chunks_merge_nearer_global_face_id(self):
        vertices = np.array(
            [
                [-1.6, -1.6, 4.0],
                [1.6, -1.6, 4.0],
                [0.0, 1.6, 4.0],
                [-0.8, -0.8, 2.0],
                [0.8, -0.8, 2.0],
                [0.0, 0.8, 2.0],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)

        visible, face_ids = rasterize_visible_faces(
            vertices,
            faces,
            self.intrinsics,
            resolution=(64, 64),
            context=self.context,
            max_faces_per_pass=1,
            return_face_ids=True,
        )

        np.testing.assert_array_equal(visible, [False, True])
        self.assertEqual(face_ids[32, 32], 1)

    def test_unreferenced_tiny_depth_does_not_destabilize_inferred_planes(self):
        vertices = np.array(
            [
                [-0.8, -0.8, 2.0],
                [0.8, -0.8, 2.0],
                [0.0, 0.8, 2.0],
                [-1.6, -1.6, 4.0],
                [1.6, -1.6, 4.0],
                [0.0, 1.6, 4.0],
                [0.0, 0.0, 1e-12],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)

        visible = rasterize_visible_faces(
            vertices,
            faces,
            self.intrinsics,
            resolution=(64, 64),
            context=self.context,
        )

        np.testing.assert_array_equal(visible, [True, False])

    def test_near_far_clipping_rejects_outside_and_keeps_straddling_face(self):
        vertices = np.array(
            [
                [-0.4, -0.4, 0.5],
                [0.0, -0.4, 0.5],
                [-0.2, 0.0, 0.5],
                [0.0, -4.0, 5.0],
                [4.0, -4.0, 5.0],
                [2.0, 0.0, 5.0],
                [-0.2, -0.1, 0.5],
                [0.2, -0.4, 2.0],
                [0.8, 0.4, 2.0],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int32)

        visible = rasterize_visible_faces(
            vertices,
            faces,
            self.intrinsics,
            resolution=(64, 64),
            near=1.0,
            far=4.0,
            context=self.context,
        )

        np.testing.assert_array_equal(visible, [False, False, True])

    def test_cuda_geometry_validation_does_not_copy_inputs_to_cpu(self):
        vertices = torch.tensor(
            [[-0.5, -0.5, 2.0], [0.5, -0.5, 2.0], [0.0, 0.5, 2.0]],
            dtype=torch.float32,
            device=self.context.device,
        )
        faces = torch.tensor(
            [[0, 1, 2]], dtype=torch.int32, device=self.context.device
        )
        intrinsics = torch.as_tensor(
            self.intrinsics, dtype=torch.float32, device=self.context.device
        )
        input_pointers = {
            vertices.data_ptr(),
            faces.data_ptr(),
            intrinsics.data_ptr(),
        }
        original_cpu = torch.Tensor.cpu

        def guarded_cpu(tensor, *args, **kwargs):
            if tensor.is_cuda and tensor.data_ptr() in input_pointers:
                raise AssertionError("input geometry copied to CPU")
            return original_cpu(tensor, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "cpu", guarded_cpu):
            visible = rasterize_visible_faces(
                vertices,
                faces,
                intrinsics,
                resolution=(64, 64),
                context=self.context,
            )

        np.testing.assert_array_equal(visible, [True])

    def test_raw_context_is_rejected(self):
        vertices = np.array(
            [[-0.5, -0.5, 2.0], [0.5, -0.5, 2.0], [0.0, 0.5, 2.0]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2]], dtype=np.int32)

        with self.assertRaisesRegex(TypeError, "RasterizerContext"):
            rasterize_visible_faces(
                vertices,
                faces,
                self.intrinsics,
                resolution=(64, 64),
                context=self.context.context,
                device=self.context.device,
            )

    @staticmethod
    def _extreme_depth_geometry():
        depths = (0.001, 4000.0, 4001.0)
        vertices = []
        for depth in depths:
            vertices.extend(
                [
                    [-0.4 * depth, -0.4 * depth, depth],
                    [0.4 * depth, -0.4 * depth, depth],
                    [0.0, 0.4 * depth, depth],
                ]
            )
        return (
            np.asarray(vertices, dtype=np.float32),
            np.arange(9, dtype=np.int32).reshape(3, 3),
        )

    def test_inference_rejects_reviewer_extreme_depth_ratio(self):
        vertices, faces = self._extreme_depth_geometry()

        with self.assertRaisesRegex(ValueError, "far/near ratio"):
            rasterize_visible_faces(
                vertices,
                faces,
                self.intrinsics,
                resolution=(64, 64),
                context=self.context,
                max_faces_per_pass=1,
            )

    def test_explicit_safe_planes_skip_referenced_bounds(self):
        vertices, faces = self._extreme_depth_geometry()

        with mock.patch(
            "nb_code.texture_projection.rasterizer._referenced_depth_bounds",
            side_effect=AssertionError("bounds helper must not run"),
        ):
            visible = rasterize_visible_faces(
                vertices,
                faces,
                self.intrinsics,
                resolution=(64, 64),
                near=1.0,
                far=5000.0,
                context=self.context,
            )

        np.testing.assert_array_equal(visible, [False, True, False])

    def test_rasterization_runs_under_torch_inference_mode(self):
        import nvdiffrast.torch as dr

        vertices = np.array(
            [[-0.5, -0.5, 2.0], [0.5, -0.5, 2.0], [0.0, 0.5, 2.0]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        original_rasterize = dr.rasterize

        def guarded_rasterize(*args, **kwargs):
            self.assertTrue(torch.is_inference_mode_enabled())
            return original_rasterize(*args, **kwargs)

        with mock.patch.object(dr, "rasterize", guarded_rasterize):
            visible = rasterize_visible_faces(
                vertices,
                faces,
                self.intrinsics,
                resolution=(64, 64),
                near=1.0,
                far=10.0,
                context=self.context,
            )

        np.testing.assert_array_equal(visible, [True])


if __name__ == "__main__":
    unittest.main()
