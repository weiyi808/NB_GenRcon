"""Construction and reduction helpers for sparse observation pyramids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from genrecon.observation_texture.decoder_cache import (
    STAGES,
    DecoderObservationRecord,
    ObservationPyramidCache,
)


_INTEGER_COORD_DTYPES = (torch.int32, torch.int64)
_PLAN_FACTORY_SENTINEL = object()


@dataclass(frozen=True, init=False)
class SupportedReductionPlan:
    """Immutable mapping analysis reused by repeated feature reductions."""

    order: torch.Tensor
    segment_parents: torch.Tensor
    segment_lengths: torch.Tensor
    parent_count: int
    child_count: int
    device: torch.device
    source_tensor_id: int
    source_storage_id: int
    source_data_ptr: int
    source_storage_offset: int
    source_stride: tuple[int, ...]
    source_device: torch.device
    source_dtype: torch.dtype
    source_version: int
    order_version: int
    segment_parents_version: int
    segment_lengths_version: int

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise TypeError(
            "SupportedReductionPlan instances must be created by "
            "build_supported_reduction_plan"
        )

    @classmethod
    def _from_factory(
        cls,
        sentinel: object,
        *,
        order: torch.Tensor,
        segment_parents: torch.Tensor,
        segment_lengths: torch.Tensor,
        parent_count: int,
        child_count: int,
        device: torch.device,
        source_parent_indices: torch.Tensor,
    ) -> "SupportedReductionPlan":
        if sentinel is not _PLAN_FACTORY_SENTINEL:
            raise TypeError("invalid SupportedReductionPlan factory token")
        indices = _require_tensor("parent_indices", source_parent_indices)
        if indices.dtype != torch.int64 or indices.ndim != 1:
            raise ValueError("parent_indices must be int64 with shape (N,)")

        instance = object.__new__(cls)
        initial_values = {
            "order": order,
            "segment_parents": segment_parents,
            "segment_lengths": segment_lengths,
            "parent_count": parent_count,
            "child_count": child_count,
            "device": device,
            "source_tensor_id": id(indices),
            "source_storage_id": int(indices.untyped_storage()._cdata),
            "source_data_ptr": int(indices.data_ptr()),
            "source_storage_offset": int(indices.storage_offset()),
            "source_stride": tuple(int(value) for value in indices.stride()),
            "source_device": indices.device,
            "source_dtype": indices.dtype,
            "source_version": None,
            "order_version": None,
            "segment_parents_version": None,
            "segment_lengths_version": None,
        }
        for name, value in initial_values.items():
            object.__setattr__(instance, name, value)
        _validate_plan_structure(instance, require_versions=False)

        object.__setattr__(instance, "source_version", indices._version)
        object.__setattr__(instance, "order_version", order._version)
        object.__setattr__(instance, "segment_parents_version", segment_parents._version)
        object.__setattr__(instance, "segment_lengths_version", segment_lengths._version)
        _validate_plan_structure(instance)
        return instance


def _require_tensor(name: str, value: Any) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if value.device.type not in ("cpu", "cuda"):
        raise ValueError(f"{name} must be stored on CPU or CUDA")
    return value


def _validate_coordinate_tensor(name: str, value: Any) -> torch.Tensor:
    coords = _require_tensor(name, value)
    if coords.ndim != 2 or tuple(coords.shape[1:]) != (4,):
        raise ValueError(f"{name} must have shape (P, 4)")
    if coords.dtype not in _INTEGER_COORD_DTYPES:
        raise ValueError(f"{name} must use torch.int32 or torch.int64")
    if int(coords.shape[0]) == 0:
        raise ValueError(f"{name} must contain at least one point")
    if int(torch.unique(coords, dim=0).shape[0]) != int(coords.shape[0]):
        raise ValueError(f"{name} coordinates must be unique")
    return coords


def _lexicographic_order(rows: torch.Tensor) -> torch.Tensor:
    order = torch.arange(rows.shape[0], device=rows.device, dtype=torch.int64)
    for column in range(rows.shape[1] - 1, -1, -1):
        order = order[torch.argsort(rows[order, column], stable=True)]
    return order


def build_supported_reduction_plan(
    parent_indices: torch.Tensor,
    parent_count: int,
    *,
    validate: bool = True,
) -> SupportedReductionPlan:
    """Build stable grouping metadata once for reuse at bind/load time."""

    indices = _require_tensor("parent_indices", parent_indices)
    if indices.dtype != torch.int64 or indices.ndim != 1:
        raise ValueError("parent_indices must be int64 with shape (N,)")
    if type(parent_count) is not int or parent_count <= 0:
        raise ValueError("parent_count must be a positive int")
    if type(validate) is not bool:
        raise ValueError("validate must be a bool")
    if validate and indices.numel() and (
        int(indices.min()) < 0 or int(indices.max()) >= parent_count
    ):
        raise ValueError("parent_indices contain values outside parent_count")

    child_count = int(indices.shape[0])
    order = torch.argsort(indices, stable=True)
    sorted_indices = indices[order]
    segment_parents, segment_lengths = torch.unique_consecutive(
        sorted_indices, return_counts=True
    )
    return SupportedReductionPlan._from_factory(
        _PLAN_FACTORY_SENTINEL,
        order=order,
        segment_parents=segment_parents,
        segment_lengths=segment_lengths,
        parent_count=parent_count,
        child_count=child_count,
        device=indices.device,
        source_parent_indices=indices,
    )


def build_parent_indices(
    child_coords: torch.Tensor, parent_coords: torch.Tensor
) -> torch.Tensor:
    """Return each child row's exact row index in its spatial parent tensor."""

    child = _validate_coordinate_tensor("child_coords", child_coords)
    parent = _validate_coordinate_tensor("parent_coords", parent_coords)
    if child.device != parent.device:
        raise ValueError("child_coords and parent_coords must be on the same device")
    if child.dtype != parent.dtype:
        raise ValueError("child_coords and parent_coords must use the same dtype")

    parent_of_child = torch.cat(
        (child[:, :1], torch.div(child[:, 1:], 2, rounding_mode="floor")), dim=1
    )
    # int64 coordinates make the fixed-width lexicographic sort collision-free
    # without offset or stride arithmetic that could overflow.
    keys = torch.cat((parent.to(torch.int64), parent_of_child.to(torch.int64)), dim=0)
    parent_count = int(parent.shape[0])
    child_count = int(child.shape[0])
    origin = torch.arange(parent_count + child_count, device=keys.device, dtype=torch.int64)
    is_parent = origin < parent_count

    order = _lexicographic_order(keys)
    sorted_keys = keys[order]
    sorted_origin = origin[order]
    sorted_is_parent = is_parent[order]
    parent_positions = torch.nonzero(sorted_is_parent, as_tuple=False).flatten()
    sorted_parent_rank = torch.cumsum(sorted_is_parent.to(torch.int64), dim=0) - 1
    child_positions = torch.nonzero(~sorted_is_parent, as_tuple=False).flatten()
    safe_parent_rank = sorted_parent_rank[child_positions].clamp_min(0)
    candidate_positions = parent_positions[safe_parent_rank]
    matched = sorted_parent_rank[child_positions] >= 0
    matched &= torch.all(sorted_keys[child_positions] == sorted_keys[candidate_positions], dim=1)
    if not bool(torch.all(matched)):
        raise ValueError("child_coords contain a missing parent")

    child_origin = sorted_origin[child_positions] - parent_count
    result = torch.empty(child_count, dtype=torch.int64, device=child.device)
    result[child_origin] = sorted_origin[candidate_positions]
    return result


def _validate_reduction_inputs(
    child_features: Any,
    child_support: Any,
    parent_indices: Any,
    parent_count: Any,
    validate: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    features = _require_tensor("child_features", child_features)
    support = _require_tensor("child_support", child_support)
    indices = _require_tensor("parent_indices", parent_indices)
    if features.ndim != 2:
        raise ValueError("child_features must have shape (N, C)")
    if not torch.is_floating_point(features):
        raise ValueError("child_features must use a floating-point dtype")
    if support.dtype != torch.bool or support.ndim != 1:
        raise ValueError("child_support must be bool with shape (N,)")
    if indices.dtype != torch.int64 or indices.ndim != 1:
        raise ValueError("parent_indices must be int64 with shape (N,)")
    child_count = int(features.shape[0])
    if int(support.shape[0]) != child_count:
        raise ValueError("child_support must have one value per child row")
    if int(indices.shape[0]) != child_count:
        raise ValueError("parent_indices must have one value per child row")
    if features.device != support.device or features.device != indices.device:
        raise ValueError("child_features, child_support, and parent_indices must share a device")
    if type(parent_count) is not int or parent_count <= 0:
        raise ValueError("parent_count must be a positive int")
    if type(validate) is not bool:
        raise ValueError("validate must be a bool")
    if validate:
        if not bool(torch.isfinite(features).all()):
            raise ValueError("child_features must contain only finite values")
        if indices.numel() and (
            int(indices.min()) < 0 or int(indices.max()) >= parent_count
        ):
            raise ValueError("parent_indices contain values outside parent_count")
    return features, support, indices, parent_count


def _validate_plan_structure(
    plan: SupportedReductionPlan, *, require_versions: bool = True
) -> None:
    binding_metadata = (
        plan.source_tensor_id,
        plan.source_storage_id,
        plan.source_data_ptr,
        plan.source_storage_offset,
        plan.source_stride,
        plan.source_device,
        plan.source_dtype,
    )
    if require_versions:
        binding_metadata += (
            plan.source_version,
            plan.order_version,
            plan.segment_parents_version,
            plan.segment_lengths_version,
        )
    if any(value is None for value in binding_metadata):
        raise ValueError("plan binding metadata must be complete")
    integer_metadata = (
        ("source_tensor_id", plan.source_tensor_id),
        ("source_storage_id", plan.source_storage_id),
        ("source_data_ptr", plan.source_data_ptr),
        ("source_storage_offset", plan.source_storage_offset),
    )
    if require_versions:
        integer_metadata += (
            ("source_version", plan.source_version),
            ("order_version", plan.order_version),
            ("segment_parents_version", plan.segment_parents_version),
            ("segment_lengths_version", plan.segment_lengths_version),
        )
    for name, value in integer_metadata:
        if type(value) is not int or value < 0:
            raise ValueError(f"plan {name} metadata must be a valid integer")
    if not isinstance(plan.device, torch.device) or plan.device.type not in ("cpu", "cuda"):
        raise ValueError("plan device metadata is invalid")
    if not isinstance(plan.source_device, torch.device) or plan.source_device != plan.device:
        raise ValueError("plan source device metadata is inconsistent")
    if plan.source_dtype != torch.int64:
        raise ValueError("plan source dtype metadata is inconsistent")
    if (
        not isinstance(plan.source_stride, tuple)
        or len(plan.source_stride) != 1
        or any(type(value) is not int for value in plan.source_stride)
    ):
        raise ValueError("plan source layout metadata is inconsistent")

    if not isinstance(plan.parent_count, int) or plan.parent_count <= 0:
        raise ValueError("plan parent_count must be a positive int")
    if not isinstance(plan.child_count, int) or plan.child_count < 0:
        raise ValueError("plan child_count must be a nonnegative int")
    tensors = (
        ("plan.order", plan.order),
        ("plan.segment_parents", plan.segment_parents),
        ("plan.segment_lengths", plan.segment_lengths),
    )
    for name, value in tensors:
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor")
        if value.dtype != torch.int64 or value.ndim != 1:
            raise ValueError(f"{name} must be int64 with shape (N,)")
        if value.device != plan.device:
            raise ValueError(f"{name} device is inconsistent with plan device")
    if require_versions:
        versions = (
            ("plan.order", plan.order, plan.order_version),
            ("plan.segment_parents", plan.segment_parents, plan.segment_parents_version),
            ("plan.segment_lengths", plan.segment_lengths, plan.segment_lengths_version),
        )
        for name, value, expected_version in versions:
            if value._version != expected_version:
                raise ValueError(f"{name} version metadata is inconsistent")

    if int(plan.order.shape[0]) != plan.child_count:
        raise ValueError("plan.order must be a permutation of child rows")
    if plan.child_count:
        expected_order = torch.arange(
            plan.child_count, dtype=torch.int64, device=plan.order.device
        )
        if not bool(torch.equal(torch.sort(plan.order).values, expected_order)):
            raise ValueError("plan.order must be a permutation of child rows")

    if int(plan.segment_parents.shape[0]) != int(plan.segment_lengths.shape[0]):
        raise ValueError("plan segment metadata lengths must match")
    if plan.segment_lengths.numel():
        if not bool(torch.all(plan.segment_lengths > 0)):
            raise ValueError("plan segment_lengths must be positive")
        if int(plan.segment_lengths.sum()) != plan.child_count:
            raise ValueError("plan segment_lengths must sum to child_count")
        if int(torch.min(plan.segment_parents)) < 0 or int(torch.max(plan.segment_parents)) >= plan.parent_count:
            raise ValueError("plan segment_parents are out of range")
        if plan.segment_parents.numel() > 1:
            differences = torch.diff(plan.segment_parents)
            if bool(torch.any(differences == 0)):
                raise ValueError("plan segment_parents must not contain duplicates")
            if not bool(torch.all(differences > 0)):
                raise ValueError("plan segment_parents must be sorted")
    elif plan.child_count:
        raise ValueError("plan segment_lengths must sum to child_count")


def _validate_reduction_plan(
    plan: SupportedReductionPlan,
    features: torch.Tensor,
    indices: torch.Tensor,
    parent_count: int,
) -> None:
    if not isinstance(plan, SupportedReductionPlan):
        raise ValueError("plan must be a SupportedReductionPlan")
    if plan.parent_count != parent_count:
        raise ValueError("plan parent_count is incompatible with parent_count")
    if plan.child_count != int(features.shape[0]):
        raise ValueError("plan child_count is incompatible with child rows")
    if plan.device != features.device or plan.device != indices.device:
        raise ValueError("plan device is incompatible with reduction tensors")
    tensors = (
        ("plan.order", plan.order),
        ("plan.segment_parents", plan.segment_parents),
        ("plan.segment_lengths", plan.segment_lengths),
    )
    for name, value in tensors:
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor")
        if value.dtype != torch.int64 or value.ndim != 1:
            raise ValueError(f"{name} must be int64 with shape (N,)")
        if value.device != plan.device:
            raise ValueError(f"{name} must be on the plan device")
    versions = (
        ("plan.order", plan.order, plan.order_version),
        ("plan.segment_parents", plan.segment_parents, plan.segment_parents_version),
        ("plan.segment_lengths", plan.segment_lengths, plan.segment_lengths_version),
    )
    for name, value, expected_version in versions:
        if value._version != expected_version:
            raise ValueError(f"{name} version changed")
    if int(plan.order.shape[0]) != plan.child_count:
        raise ValueError("plan.order length is incompatible with child rows")
    if int(plan.segment_parents.shape[0]) != int(plan.segment_lengths.shape[0]):
        raise ValueError("plan segment metadata lengths must match")
    current_metadata = (
        id(indices),
        int(indices.untyped_storage()._cdata),
        int(indices.data_ptr()),
        int(indices.storage_offset()),
        tuple(int(value) for value in indices.stride()),
        indices.device,
        indices.dtype,
    )
    expected_metadata = (
        plan.source_tensor_id,
        plan.source_storage_id,
        plan.source_data_ptr,
        plan.source_storage_offset,
        plan.source_stride,
        plan.source_device,
        plan.source_dtype,
    )
    if current_metadata != expected_metadata:
        raise ValueError("plan is bound to a different parent_indices mapping")
    if indices._version != plan.source_version:
        raise ValueError("plan source parent_indices version changed")


def reduce_supported_features(
    child_features: torch.Tensor,
    child_support: torch.Tensor,
    parent_indices: torch.Tensor,
    parent_count: int,
    *,
    validate: bool = True,
    plan: SupportedReductionPlan | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce features, reusing a plan built once at bind/load when supplied."""

    if plan is None and validate is False:
        raise ValueError("validate=False requires a precomputed plan")
    features, support, indices, parent_count = _validate_reduction_inputs(
        child_features, child_support, parent_indices, parent_count, validate
    )
    if plan is None:
        plan = build_supported_reduction_plan(indices, parent_count, validate=True)
    else:
        _validate_reduction_plan(plan, features, indices, parent_count)
    feature_count = int(features.shape[1])
    if int(features.shape[0]) == 0:
        return (
            torch.zeros(
                (parent_count, feature_count), dtype=features.dtype, device=features.device
            ),
            torch.zeros(parent_count, dtype=torch.bool, device=features.device),
            torch.zeros(parent_count, dtype=torch.int32, device=features.device),
        )

    # The plan fixes duplicate-destination order and keeps mapping analysis out
    # of the repeated reduction hot path.
    sorted_support = support[plan.order]
    accumulator_dtype = torch.float64 if features.dtype == torch.float64 else torch.float32
    sorted_features = features[plan.order].to(accumulator_dtype)
    sorted_features = torch.where(
        sorted_support.unsqueeze(1),
        sorted_features,
        torch.zeros_like(sorted_features),
    )
    segment_sums = torch.segment_reduce(
        sorted_features, reduce="sum", lengths=plan.segment_lengths
    )
    segment_ends = torch.cumsum(plan.segment_lengths, dim=0) - 1
    segment_starts = segment_ends - plan.segment_lengths + 1
    previous_positions = (segment_starts - 1).clamp_min(0)
    support_cumulative = sorted_support.to(torch.int64).cumsum(dim=0)
    previous_counts = support_cumulative[previous_positions]
    segment_counts = support_cumulative[segment_ends] - torch.where(
        segment_starts > 0, previous_counts, torch.zeros_like(previous_counts)
    )
    segment_means = segment_sums / segment_counts.clamp_min(1).to(accumulator_dtype).unsqueeze(1)

    accumulated_features = torch.zeros(
        (parent_count, feature_count), dtype=accumulator_dtype, device=features.device
    ).index_copy(0, plan.segment_parents, segment_means)
    accumulated_counts = torch.zeros(
        parent_count, dtype=torch.int64, device=features.device
    ).index_copy(0, plan.segment_parents, segment_counts)
    reduced_support = accumulated_counts > 0
    return (
        accumulated_features.to(features.dtype),
        reduced_support,
        accumulated_counts.to(torch.int32),
    )


def build_observation_pyramid(
    final: DecoderObservationRecord, stage_coords: dict[str, torch.Tensor]
) -> ObservationPyramidCache:
    """Build and validate a CPU-resident observation pyramid cache."""

    if not isinstance(final, DecoderObservationRecord):
        raise ValueError("final must be a DecoderObservationRecord")
    final.validate()
    if not isinstance(stage_coords, dict) or set(stage_coords) != set(STAGES):
        raise ValueError(f"stage_coords must have exact stage keys {STAGES}")
    stage_coords_cpu: dict[str, torch.Tensor] = {}
    for stage in STAGES:
        value = _require_tensor(f"stage_coords[{stage!r}]", stage_coords[stage])
        stage_coords_cpu[stage] = value.detach().cpu().contiguous()

    if not torch.equal(final.coords, stage_coords_cpu["64"]):
        raise ValueError("final.coords must equal stage_coords['64'] row-for-row")
    pyramid = ObservationPyramidCache(
        final=final,
        stage_coords=stage_coords_cpu,
        parent_indices={
            "64_to_128": build_parent_indices(
                stage_coords_cpu["64"], stage_coords_cpu["128"]
            ),
            "128_to_256": build_parent_indices(
                stage_coords_cpu["128"], stage_coords_cpu["256"]
            ),
        },
    )
    return pyramid.validate()
