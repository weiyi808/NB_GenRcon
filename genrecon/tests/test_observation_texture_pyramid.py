import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import torch

from genrecon.observation_texture.decoder_cache import (
    DecoderObservationRecord,
    ObservationPyramidCache,
)
from genrecon.observation_texture.pyramid import (
    _PLAN_FACTORY_SENTINEL,
    SupportedReductionPlan,
    build_supported_reduction_plan,
    build_observation_pyramid,
    build_parent_indices,
    reduce_supported_features,
)


def coords(values: list[list[int]], dtype: torch.dtype = torch.int32) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype)


def observation_record() -> DecoderObservationRecord:
    return DecoderObservationRecord(
        coords=coords([[0, 4, 0, 0], [0, 0, 0, 0]]),
        generated_rgb=torch.full((2, 3), 0.25),
        observed_rgb=torch.full((2, 1, 3), 0.5),
        reliability=torch.ones((2, 1, 4)),
        observation_mask=torch.ones((2, 1), dtype=torch.bool),
        target_rgb=torch.full((2, 3), 0.5),
        target_mask=torch.ones(2, dtype=torch.bool),
        edges=torch.tensor([[0, 1]], dtype=torch.int64),
        camera_ids=torch.tensor([3], dtype=torch.int32),
    )


class ParentIndexTests(unittest.TestCase):
    def test_shuffled_rows_preserve_child_order_and_return_exact_parent_rows(self) -> None:
        child = coords(
            [
                [4, 3, -1, 5],
                [2, -3, 0, 1],
                [4, 2, -2, 4],
                [2, -4, 1, 0],
            ]
        )
        parent = coords(
            [
                [2, -2, 0, 0],
                [4, 1, -1, 2],
                [2, -2, 0, 0],
            ]
        )
        with self.assertRaisesRegex(ValueError, "unique"):
            build_parent_indices(child, parent)

        parent = coords(
            [
                [4, 1, -1, 2],
                [2, -2, 0, 0],
                [4, 1, -1, 2],
            ]
        )
        with self.assertRaisesRegex(ValueError, "unique"):
            build_parent_indices(child, parent)

        parent = coords(
            [
                [4, 1, -1, 2],
                [2, -2, 0, 0],
                [7, 0, 0, 0],
            ]
        )
        self.assertEqual(
            build_parent_indices(child, parent).tolist(),
            [0, 1, 0, 1],
        )

    def test_sparse_subdivision_and_negative_coordinates_use_floor_division(self) -> None:
        child = coords(
            [
                [3, -3, -1, -1],
                [3, -4, -2, -2],
                [3, -3, -1, 1],
                [8, 5, 7, 9],
            ],
            dtype=torch.int64,
        )
        parent = coords(
            [
                [8, 2, 3, 4],
                [3, -2, -1, 0],
                [3, -2, -1, -1],
            ],
            dtype=torch.int64,
        )
        self.assertEqual(build_parent_indices(child, parent).tolist(), [2, 2, 1, 0])

    def test_missing_parent_and_duplicate_coordinates_are_rejected(self) -> None:
        child = coords([[0, 0, 0, 0], [0, 2, 0, 0]])
        parent = coords([[0, 0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "missing parent"):
            build_parent_indices(child, parent)

        with self.assertRaisesRegex(ValueError, "unique"):
            build_parent_indices(coords([[0, 0, 0, 0], [0, 0, 0, 0]]), parent)
        with self.assertRaisesRegex(ValueError, "unique"):
            build_parent_indices(child, coords([[0, 0, 0, 0], [0, 0, 0, 0]]))

    def test_parent_index_validation_rejects_malformed_inputs(self) -> None:
        child = coords([[0, 0, 0, 0]])
        parent = coords([[0, 0, 0, 0]])
        invalid = (
            (child.to(torch.int64), parent, "dtype"),
            (child, parent.to(torch.int64), "dtype"),
            (child.reshape(1, 1, 4), parent, "shape"),
            (child, parent.reshape(1, 1, 4), "shape"),
            (child[:0], parent, "at least one"),
            (child, parent[:0], "at least one"),
            (None, parent, "Tensor"),
        )
        for invalid_child, invalid_parent, message in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                build_parent_indices(invalid_child, invalid_parent)

    def test_parent_index_calls_are_bit_identical(self) -> None:
        child = coords([[0, 3, 1, 0], [0, 2, 0, 1], [0, 1, 1, 0]])
        parent = coords([[0, 1, 0, 0], [0, 0, 0, 0]])
        expected = build_parent_indices(child, parent)
        for _ in range(5):
            actual = build_parent_indices(child, parent)
            self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_parent_index_cuda_matches_cpu(self) -> None:
        child = coords([[0, -3, 1, 2], [0, 2, 0, 1]], dtype=torch.int64)
        parent = coords([[0, -2, 0, 1], [0, 1, 0, 0]], dtype=torch.int64)
        cpu = build_parent_indices(child, parent)
        cuda = build_parent_indices(child.cuda(), parent.cuda()).cpu()
        self.assertTrue(torch.equal(cuda, cpu))


class SupportedReductionTests(unittest.TestCase):
    def test_supported_rows_are_meaned_with_counts_and_mask(self) -> None:
        features = torch.tensor([[1.0, 2.0], [3.0, 6.0], [99.0, 99.0], [5.0, 10.0]])
        support = torch.tensor([True, True, False, True])
        indices = torch.tensor([1, 0, 1, 0], dtype=torch.int64)
        reduced, reduced_support, counts = reduce_supported_features(
            features, support, indices, parent_count=3
        )
        self.assertTrue(torch.equal(reduced, torch.tensor([[4.0, 8.0], [1.0, 2.0], [0.0, 0.0]])))
        self.assertTrue(torch.equal(reduced_support, torch.tensor([True, True, False])))
        self.assertTrue(torch.equal(counts, torch.tensor([2, 1, 0], dtype=torch.int32)))
        self.assertTrue(torch.equal(reduced[2], torch.zeros(2)))

    def test_shuffled_children_and_all_unsupported_are_deterministic(self) -> None:
        features = torch.tensor([[8.0], [2.0], [4.0]])
        support = torch.tensor([True, False, True])
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        result = reduce_supported_features(features, support, indices, 2)
        self.assertTrue(torch.equal(result[0], torch.tensor([[0.0], [6.0]])))
        all_unsupported = reduce_supported_features(
            features, torch.zeros(3, dtype=torch.bool), indices, 2
        )
        self.assertTrue(torch.equal(all_unsupported[0], torch.zeros((2, 1))))
        self.assertTrue(torch.equal(all_unsupported[1], torch.zeros(2, dtype=torch.bool)))
        self.assertTrue(torch.equal(all_unsupported[2], torch.zeros(2, dtype=torch.int32)))

    def test_gradient_reaches_only_supported_children_with_mean_scale(self) -> None:
        features = torch.tensor([[1.0], [3.0], [5.0]], requires_grad=True)
        support = torch.tensor([True, True, False])
        indices = torch.tensor([0, 0, 1], dtype=torch.int64)
        reduced, _, _ = reduce_supported_features(features, support, indices, 2)
        reduced.sum().backward()
        self.assertTrue(torch.equal(features.grad, torch.tensor([[0.5], [0.5], [0.0]])))

    def test_float16_large_group_uses_finite_accumulation_and_gradient(self) -> None:
        features = torch.full((128, 1), 1000.0, dtype=torch.float16, requires_grad=True)
        support = torch.ones(128, dtype=torch.bool)
        indices = torch.zeros(128, dtype=torch.int64)
        reduced, reduced_support, counts = reduce_supported_features(features, support, indices, 1)
        self.assertTrue(torch.isfinite(reduced).all())
        self.assertTrue(torch.equal(reduced, torch.tensor([[1000.0]], dtype=torch.float16)))
        self.assertTrue(torch.equal(reduced_support, torch.tensor([True])))
        self.assertTrue(torch.equal(counts, torch.tensor([128], dtype=torch.int32)))
        reduced.sum().backward()
        self.assertTrue(torch.isfinite(features.grad).all())
        self.assertTrue(torch.equal(features.grad, torch.full_like(features, 1 / 128)))

    def test_duplicate_destinations_are_grouped_in_stable_row_order(self) -> None:
        features = torch.tensor(
            [[1.0e8], [1.0], [-1.0e8], [3.0], [5.0]], dtype=torch.float32
        )
        support = torch.tensor([True, True, True, False, True])
        indices = torch.tensor([1, 0, 1, 0, 1], dtype=torch.int64)
        with patch.object(torch.Tensor, "index_add", side_effect=AssertionError("index_add used")), patch.object(
            torch.Tensor, "index_add_", side_effect=AssertionError("index_add_ used")
        ):
            result = reduce_supported_features(features, support, indices, 2)
        self.assertTrue(torch.equal(result[0], torch.tensor([[1.0], [5.0 / 3.0]])))
        self.assertTrue(torch.equal(result[1], torch.tensor([True, True])))
        self.assertTrue(torch.equal(result[2], torch.tensor([1, 3], dtype=torch.int32)))

    def test_all_unsupported_and_zero_child_rows_return_exact_zero_outputs(self) -> None:
        empty = reduce_supported_features(
            torch.empty((0, 2), dtype=torch.float32),
            torch.empty(0, dtype=torch.bool),
            torch.empty(0, dtype=torch.int64),
            3,
        )
        self.assertEqual(tuple(empty[0].shape), (3, 2))
        self.assertTrue(torch.equal(empty[0], torch.zeros((3, 2))))
        self.assertTrue(torch.equal(empty[1], torch.zeros(3, dtype=torch.bool)))
        self.assertTrue(torch.equal(empty[2], torch.zeros(3, dtype=torch.int32)))

        features = torch.full((4, 2), 7.0)
        unsupported = reduce_supported_features(
            features,
            torch.zeros(4, dtype=torch.bool),
            torch.tensor([2, 0, 2, 1], dtype=torch.int64),
            3,
        )
        self.assertTrue(torch.equal(unsupported[0], torch.zeros((3, 2))))
        self.assertTrue(torch.equal(unsupported[1], torch.zeros(3, dtype=torch.bool)))
        self.assertTrue(torch.equal(unsupported[2], torch.zeros(3, dtype=torch.int32)))

    def test_float16_and_float32_preserve_dtype(self) -> None:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                reduced, _, _ = reduce_supported_features(
                    torch.tensor([[1, 3], [3, 5]], dtype=dtype),
                    torch.tensor([True, True]),
                    torch.tensor([0, 0], dtype=torch.int64),
                    1,
                )
                self.assertEqual(reduced.dtype, dtype)
                self.assertTrue(torch.allclose(reduced, torch.tensor([[2, 4]], dtype=dtype)))

    def test_reduction_validation_rejects_malformed_or_nonfinite_inputs(self) -> None:
        features = torch.ones((2, 1))
        support = torch.tensor([True, False])
        indices = torch.tensor([0, 0], dtype=torch.int64)
        cases = (
            (features.to(torch.int64), support, indices, 1, "floating"),
            (features.reshape(1, 2, 1), support, indices, 1, "shape"),
            (features, support.reshape(2, 1), indices, 1, "shape"),
            (features, support, indices.to(torch.int32), 1, "int64"),
            (features, support, indices[:1], 1, "one value per child"),
            (features, support, torch.tensor([-1, 0]), 1, "outside"),
            (features, support, torch.tensor([0, 1]), 1, "outside"),
            (features, support, indices, 0, "positive"),
            (torch.tensor([[float("nan")], [1.0]]), support, indices, 1, "finite"),
            (torch.tensor([[float("inf")], [1.0]]), support, indices, 1, "finite"),
            (features, torch.empty(2, dtype=torch.bool, device="meta"), indices, 1, "CPU or CUDA"),
        )
        for invalid_features, invalid_support, invalid_indices, count, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                reduce_supported_features(invalid_features, invalid_support, invalid_indices, count)

    def test_validate_false_skips_gpu_value_reading_helpers(self) -> None:
        features = torch.tensor([[1.0], [3.0]])
        support = torch.tensor([True, False])
        indices = torch.tensor([0, 0], dtype=torch.int64)
        plan = build_supported_reduction_plan(indices, 1)
        forbidden = AssertionError("trusted reduction read tensor values on the host")
        with patch.object(torch, "min", side_effect=forbidden), patch.object(
            torch, "max", side_effect=forbidden
        ), patch.object(torch.Tensor, "min", side_effect=forbidden), patch.object(
            torch.Tensor, "max", side_effect=forbidden
        ), patch.object(torch, "isfinite", side_effect=forbidden), patch.object(
            torch.Tensor, "item", side_effect=forbidden
        ), patch.object(torch, "nonzero", side_effect=forbidden), patch.object(
            torch, "argsort", side_effect=forbidden
        ), patch.object(torch, "unique_consecutive", side_effect=forbidden):
            reduced = reduce_supported_features(
                features, support, indices, 1, validate=False, plan=plan
            )
        self.assertTrue(torch.equal(reduced[0], torch.tensor([[1.0]])))

    def test_validate_false_without_plan_requires_precomputed_plan(self) -> None:
        features = torch.tensor([[1.0], [3.0]])
        support = torch.tensor([True, False])
        indices = torch.tensor([0, 0], dtype=torch.int64)
        forbidden = AssertionError("unplanned trusted reduction read tensor values")
        with patch.object(torch, "min", side_effect=forbidden), patch.object(
            torch, "max", side_effect=forbidden
        ), patch.object(torch.Tensor, "min", side_effect=forbidden), patch.object(
            torch.Tensor, "max", side_effect=forbidden
        ), patch.object(torch, "isfinite", side_effect=forbidden), patch.object(
            torch.Tensor, "item", side_effect=forbidden
        ), patch.object(torch, "nonzero", side_effect=forbidden), patch.object(
            torch, "argsort", side_effect=forbidden
        ), patch.object(torch, "unique_consecutive", side_effect=forbidden):
            with self.assertRaisesRegex(ValueError, "precomputed plan"):
                reduce_supported_features(
                    features, support, indices, 1, validate=False
                )

    def test_plan_and_no_plan_outputs_and_gradients_are_exactly_equal(self) -> None:
        source = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
        support = torch.tensor([True, True, False])
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        no_plan_features = source.clone().requires_grad_()
        planned_features = source.clone().requires_grad_()
        plan = build_supported_reduction_plan(indices, 2)
        no_plan = reduce_supported_features(no_plan_features, support, indices, 2)
        planned = reduce_supported_features(
            planned_features, support, indices, 2, plan=plan
        )
        for planned_value, no_plan_value in zip(planned, no_plan):
            self.assertTrue(torch.equal(planned_value, no_plan_value))
        no_plan[0].sum().backward()
        planned[0].sum().backward()
        self.assertTrue(torch.equal(planned_features.grad, no_plan_features.grad))

    def test_planned_reduction_reuses_mapping_analysis(self) -> None:
        features = torch.tensor([[1.0], [3.0], [5.0]])
        support = torch.tensor([True, True, False])
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        plan = build_supported_reduction_plan(indices, 2)
        with patch.object(torch, "argsort", side_effect=AssertionError("argsort used")), patch.object(
            torch, "unique_consecutive", side_effect=AssertionError("unique_consecutive used")
        ):
            first = reduce_supported_features(features, support, indices, 2, plan=plan)
            second = reduce_supported_features(features, support, indices, 2, plan=plan)
        for first_value, second_value in zip(first, second):
            self.assertTrue(torch.equal(first_value, second_value))

    def test_plan_rejects_same_length_different_mapping(self) -> None:
        features = torch.tensor([[1.0], [3.0], [5.0]])
        support = torch.tensor([True, True, False])
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        plan = build_supported_reduction_plan(indices, 2)
        remapped_indices = torch.tensor([0, 1, 0], dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "parent_indices mapping"):
            reduce_supported_features(
                features, support, remapped_indices, 2, plan=plan
            )

    def test_plan_rejects_cloned_equal_mapping(self) -> None:
        features = torch.tensor([[1.0], [3.0], [5.0]])
        support = torch.tensor([True, True, False])
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        plan = build_supported_reduction_plan(indices, 2)
        with self.assertRaisesRegex(ValueError, "parent_indices mapping"):
            reduce_supported_features(features, support, indices.clone(), 2, plan=plan)

    def test_plan_rejects_in_place_mapping_mutation(self) -> None:
        features = torch.tensor([[1.0], [3.0], [5.0]])
        support = torch.tensor([True, True, False])
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        plan = build_supported_reduction_plan(indices, 2)
        indices[0] = 0
        with self.assertRaisesRegex(ValueError, "version"):
            reduce_supported_features(features, support, indices, 2, plan=plan)

    def test_internal_factory_rejects_malformed_structure(self) -> None:
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        plan = build_supported_reduction_plan(indices, 2)
        malformed = (
            ({"order": torch.tensor([0, 0, 2], dtype=torch.int64)}, "permutation"),
            ({"segment_lengths": torch.tensor([0, 2], dtype=torch.int64)}, "positive"),
            ({"segment_lengths": torch.tensor([1, 1], dtype=torch.int64)}, "sum"),
            ({"segment_parents": torch.tensor([1, 0], dtype=torch.int64)}, "sorted"),
            ({"segment_parents": torch.tensor([1, 1], dtype=torch.int64)}, "duplicate"),
            ({"segment_parents": torch.tensor([0, 2], dtype=torch.int64)}, "range"),
        )
        for changes, message in malformed:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                factory_args = {
                    "order": plan.order,
                    "segment_parents": plan.segment_parents,
                    "segment_lengths": plan.segment_lengths,
                    "parent_count": plan.parent_count,
                    "child_count": plan.child_count,
                    "device": plan.device,
                    "source_parent_indices": indices,
                }
                factory_args.update(changes)
                SupportedReductionPlan._from_factory(
                    _PLAN_FACTORY_SENTINEL, **factory_args
                )

    def test_public_plan_construction_and_replace_cannot_forge_provenance(self) -> None:
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        plan = build_supported_reduction_plan(indices, 2)
        with self.assertRaises(TypeError):
            SupportedReductionPlan(
                order=plan.order,
                segment_parents=plan.segment_parents,
                segment_lengths=plan.segment_lengths,
                parent_count=plan.parent_count,
                child_count=plan.child_count,
                device=plan.device,
                source_tensor_id=plan.source_tensor_id,
                source_storage_id=plan.source_storage_id,
                source_data_ptr=plan.source_data_ptr,
                source_storage_offset=plan.source_storage_offset,
                source_stride=plan.source_stride,
                source_device=plan.source_device,
                source_dtype=plan.source_dtype,
                source_version=plan.source_version,
                order_version=plan.order_version,
                segment_parents_version=plan.segment_parents_version,
                segment_lengths_version=plan.segment_lengths_version,
            )
        replacements = (
            {"source_version": plan.source_version + 1},
            {"source_parent_indices": indices.clone()},
            {"order": plan.order.clone()},
            {"segment_parents": plan.segment_parents.clone()},
            {"segment_lengths": plan.segment_lengths.clone()},
        )
        for changes in replacements:
            with self.subTest(changes=tuple(changes)):
                with self.assertRaises((TypeError, ValueError)):
                    replace(plan, **changes)

    def test_replace_cannot_forge_plan_dimensions_or_device(self) -> None:
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        plan = build_supported_reduction_plan(indices, 2)
        replacements = (
            {"child_count": plan.child_count + 1},
            {"parent_count": plan.parent_count + 1},
            {"device": torch.device("meta")},
        )
        for changes in replacements:
            with self.subTest(changes=tuple(changes)):
                with self.assertRaises((TypeError, ValueError)):
                    replace(plan, **changes)

    def test_plan_rejects_in_place_mutation_of_any_cached_tensor(self) -> None:
        features = torch.tensor([[1.0], [3.0], [5.0]])
        support = torch.tensor([True, True, False])
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        mutations = (
            ("order", lambda plan: plan.order.__setitem__(0, 1)),
            ("segment_parents", lambda plan: plan.segment_parents.__setitem__(0, 0)),
            ("segment_lengths", lambda plan: plan.segment_lengths.__setitem__(0, 2)),
        )
        for name, mutate in mutations:
            with self.subTest(name=name):
                plan = build_supported_reduction_plan(indices, 2)
                mutate(plan)
                with self.assertRaisesRegex(ValueError, f"plan\.{name} version"):
                    reduce_supported_features(features, support, indices, 2, plan=plan)

    def test_plan_is_frozen_and_repeated_calls_do_not_mutate_plan_tensors(self) -> None:
        features = torch.tensor([[1.0], [3.0], [5.0]])
        support = torch.tensor([True, True, False])
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        plan = build_supported_reduction_plan(indices, 2)
        original_tensors = (plan.order, plan.segment_parents, plan.segment_lengths)
        original_values = tuple(value.clone() for value in original_tensors)
        for _ in range(4):
            reduce_supported_features(features, support, indices, 2, plan=plan)
        for actual, original, expected in zip(
            (plan.order, plan.segment_parents, plan.segment_lengths),
            original_tensors,
            original_values,
        ):
            self.assertIs(actual, original)
            self.assertTrue(torch.equal(actual, expected))
        with self.assertRaises(FrozenInstanceError):
            plan.parent_count = 4

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_reduction_cuda_matches_cpu(self) -> None:
        features = torch.tensor([[1.0], [3.0], [9.0]])
        support = torch.tensor([True, True, False])
        indices = torch.tensor([1, 0, 1], dtype=torch.int64)
        cpu_plan = build_supported_reduction_plan(indices, 2)
        cuda_features = features.cuda()
        cuda_support = support.cuda()
        cuda_indices = indices.cuda()
        cuda_plan = build_supported_reduction_plan(cuda_indices, 2)
        cpu = reduce_supported_features(features, support, indices, 2, plan=cpu_plan)
        cuda = reduce_supported_features(
            cuda_features, cuda_support, cuda_indices, 2, plan=cuda_plan
        )
        for actual, expected in zip(cuda, cpu):
            self.assertTrue(torch.equal(actual.cpu(), expected))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_reduction_is_bit_identical_and_handles_large_float16_groups(self) -> None:
        features = torch.full((128, 1), 1000.0, dtype=torch.float16, device="cuda")
        support = torch.ones(128, dtype=torch.bool, device="cuda")
        indices = torch.zeros(128, dtype=torch.int64, device="cuda")
        plan = build_supported_reduction_plan(indices, 1)
        expected = reduce_supported_features(features, support, indices, 1, plan=plan)
        for _ in range(5):
            actual = reduce_supported_features(features, support, indices, 1, plan=plan)
            for actual_value, expected_value in zip(actual, expected):
                self.assertTrue(torch.equal(actual_value, expected_value))
        self.assertTrue(torch.isfinite(expected[0]).all())


class ObservationPyramidBuilderTests(unittest.TestCase):
    def test_build_pyramid_preserves_orders_and_builds_exact_mappings(self) -> None:
        final = observation_record()
        stage_coords = {
            "256": coords([[0, 0, 0, 0], [0, 1, 0, 0]]),
            "128": coords([[0, 2, 0, 0], [0, 0, 0, 0]]),
            "64": final.coords.clone(),
        }
        pyramid = build_observation_pyramid(final, stage_coords)
        self.assertIsInstance(pyramid, ObservationPyramidCache)
        for stage in ("256", "128", "64"):
            self.assertTrue(torch.equal(pyramid.stage_coords[stage], stage_coords[stage]))
            self.assertEqual(pyramid.stage_coords[stage].device.type, "cpu")
        self.assertEqual(pyramid.parent_indices["64_to_128"].tolist(), [0, 1])
        self.assertEqual(pyramid.parent_indices["128_to_256"].tolist(), [1, 0])
        pyramid.validate()

    def test_build_pyramid_rejects_final_stage64_mismatch_and_bad_stage_keys(self) -> None:
        final = observation_record()
        stage_coords = {
            "256": coords([[0, 0, 0, 0]]),
            "128": coords([[0, 0, 0, 0]]),
            "64": coords([[0, 3, 0, 0], [0, 0, 0, 0]]),
        }
        with self.assertRaisesRegex(ValueError, "stage_coords.*64"):
            build_observation_pyramid(final, stage_coords)
        stage_coords["32"] = stage_coords.pop("64")
        with self.assertRaisesRegex(ValueError, "stage keys"):
            build_observation_pyramid(final, stage_coords)


if __name__ == "__main__":
    unittest.main()
