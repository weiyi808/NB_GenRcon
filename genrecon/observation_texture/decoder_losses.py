"""Masked losses for frozen texture-decoder observation injection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


_TERM_NAMES = ("rgb", "gradient", "outside_support", "residual", "gate", "pbr")
_WEIGHT_NAMES = tuple(f"{name}_weight" for name in _TERM_NAMES)


def _require_float(name: str, value: Any, shape: tuple[int, ...] | None = None) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a tensor")
    if not torch.is_floating_point(value):
        raise ValueError(f"{name} must use a floating-point dtype")
    if shape is not None and tuple(value.shape) != shape:
        raise ValueError(f"{name} has invalid shape {tuple(value.shape)}, expected {shape}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain only finite values")
    return value


def _require_mask(name: str, value: Any, count: int, device: torch.device) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.dtype is not torch.bool:
        raise ValueError(f"{name} must be a bool tensor")
    if tuple(value.shape) != (count,):
        raise ValueError(f"{name} must have shape ({count},)")
    if value.device != device:
        raise ValueError(f"{name} must be on the same device as prediction")
    return value


def _zero(reference: torch.Tensor, anchor: torch.Tensor | None = None) -> torch.Tensor:
    anchor = reference if anchor is None else anchor
    flattened = anchor.reshape(-1)
    if flattened.numel():
        return flattened[:1].float().sum() * 0.0
    return anchor.float().sum() * 0.0


def _charbonnier(delta: torch.Tensor) -> torch.Tensor:
    values = delta.float()
    return torch.sqrt(values.square() + 1e-6).mean()


def _masked_charbonnier(
    delta: torch.Tensor, mask: torch.Tensor, anchor: torch.Tensor
) -> torch.Tensor:
    if not bool(mask.any()):
        return _zero(delta, anchor)
    return _charbonnier(delta[mask])


def _validate_edges(edges: torch.Tensor, count: int, device: torch.device) -> torch.Tensor:
    if not isinstance(edges, torch.Tensor) or edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("edges must have shape (E, 2)")
    if edges.dtype is not torch.int64:
        raise ValueError("edges must use torch.int64")
    if edges.device != device:
        raise ValueError("edges must be on the same device as prediction")
    if edges.numel() and (bool((edges < 0).any()) or bool((edges >= count).any())):
        raise ValueError("edges contain an out-of-range vertex index")
    return edges.to(torch.long)


def _stage_term(
    values: Mapping[str, torch.Tensor],
    name: str,
    reference: torch.Tensor,
    stage_supports: Mapping[str, torch.Tensor] | None,
    observation_support: torch.Tensor,
    anchor: torch.Tensor,
) -> torch.Tensor:
    if not isinstance(values, Mapping):
        raise ValueError(f"{name}s must be a mapping")
    if not values:
        return _zero(reference, anchor)
    expected_stages = set(values)
    if any(not isinstance(stage, str) or stage not in {"256", "128", "64"} for stage in expected_stages):
        raise ValueError(f"{name}s contain unsupported stage keys")
    if name == "gate" and stage_supports is not None and set(stage_supports) != expected_stages:
        raise ValueError("gates and stage_supports must have identical stage keys")
    terms = []
    reference_device = reference.device
    row_counts: dict[str, int] = {}
    for stage, value in values.items():
        tensor = _require_float(f"{name}s[{stage!r}]", value)
        if tensor.device != reference_device:
            raise ValueError(f"{name}s[{stage!r}] must be on prediction device")
        if tensor.shape[0] == 0:
            raise ValueError(f"{name}s[{stage!r}] must not be empty")
        if name == "residual":
            if tensor.ndim != 2 or tensor.shape[1] == 0:
                raise ValueError(f"residuals[{stage!r}] must have shape (P, C)")
            expected_channels = {"256": 256, "128": 128, "64": 64}[stage]
            if int(tensor.shape[1]) != expected_channels:
                raise ValueError(
                    f"residuals[{stage!r}] channels must be {expected_channels}"
                )
            row_counts[stage] = int(tensor.shape[0])
            terms.append(tensor.float().abs().mean())
            continue
        if tensor.ndim != 2 or tensor.shape[1] != 1:
            raise ValueError(f"{name}s[{stage!r}] must have shape (P, 1)")
        row_counts[stage] = int(tensor.shape[0])
        if stage_supports is not None and stage in stage_supports:
            support = stage_supports[stage]
        elif tensor.shape[0] == observation_support.shape[0]:
            support = observation_support
        else:
            raise ValueError(f"missing support for {name} stage {stage!r}")
        support = _require_mask(
            f"stage_supports[{stage!r}]", support, int(tensor.shape[0]), tensor.device
        )
        terms.append(tensor[support].float().mean() if bool(support.any()) else _zero(tensor, anchor))
    if stage_supports is not None and set(stage_supports) != set(row_counts):
        raise ValueError(f"{name}s and stage_supports must have identical stage keys")
    if len(set(row_counts.values())) == 0:
        return _zero(reference, anchor)
    return torch.stack(terms).float().mean()


def compute_decoder_observation_losses(
    *,
    prediction: torch.Tensor,
    original: torch.Tensor,
    target_rgb: torch.Tensor,
    target_mask: torch.Tensor,
    observation_support: torch.Tensor,
    owned_output_mask: torch.Tensor,
    edges: torch.Tensor,
    residuals: Mapping[str, torch.Tensor],
    gates: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
    stage_supports: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute the weighted decoder objective and every unweighted term."""
    if not isinstance(prediction, torch.Tensor) or prediction.ndim != 2 or prediction.shape[1] != 6:
        raise ValueError("prediction must have shape (P, 6)")
    count = int(prediction.shape[0])
    if count == 0:
        raise ValueError("prediction must contain at least one row")
    if original.shape != prediction.shape or original.device != prediction.device:
        raise ValueError("original shape/device must match prediction")
    _require_float("prediction", prediction)
    _require_float("original", original)
    if target_rgb.shape != (count, 3) or target_rgb.device != prediction.device:
        raise ValueError("target_rgb must have shape (P, 3) on prediction device")
    _require_float("target_rgb", target_rgb)
    target_mask = _require_mask("target_mask", target_mask, count, prediction.device)
    observation_support = _require_mask(
        "observation_support", observation_support, count, prediction.device
    )
    owned_output_mask = _require_mask(
        "owned_output_mask", owned_output_mask, count, prediction.device
    )
    edges = _validate_edges(edges, count, prediction.device)
    if not isinstance(weights, Mapping) or set(weights) != set(_WEIGHT_NAMES):
        raise ValueError(f"weights must contain exactly {sorted(_WEIGHT_NAMES)}")
    for name in _WEIGHT_NAMES:
        if not isinstance(weights[name], (int, float)) or not torch.isfinite(
            torch.tensor(float(weights[name]))
        ):
            raise ValueError(f"weights[{name!r}] must be finite")
        if float(weights[name]) < 0.0:
            raise ValueError(f"weights[{name!r}] must be non-negative")

    zero_anchor = prediction.reshape(-1)[:1].float().sum() * 0.0
    target_rows = owned_output_mask & target_mask
    if not bool(target_rows.any()):
        raise ValueError("owned target mask must contain at least one row")
    rgb = _masked_charbonnier(prediction[:, :3] - target_rgb, target_rows, prediction)

    if edges.numel():
        edge_rows = target_rows[edges[:, 0]] & target_rows[edges[:, 1]]
        pred_gradient = prediction[edges[:, 0], :3] - prediction[edges[:, 1], :3]
        target_gradient = target_rgb[edges[:, 0]] - target_rgb[edges[:, 1]]
        gradient = _masked_charbonnier(pred_gradient - target_gradient, edge_rows, prediction)
    else:
        gradient = zero_anchor

    outside_rows = owned_output_mask & ~observation_support
    outside_support = (
        (prediction[outside_rows, :3] - original[outside_rows, :3]).float().abs().mean()
        if bool(outside_rows.any())
        else zero_anchor
    )
    if set(residuals) != set(gates):
        raise ValueError("residuals and gates must have identical stage keys")
    if stage_supports is not None and set(stage_supports) != set(gates):
        raise ValueError("gates and stage_supports must have identical stage keys")
    for stage in residuals:
        residual_rows = int(residuals[stage].shape[0])
        gate_rows = int(gates[stage].shape[0])
        if residual_rows != gate_rows:
            raise ValueError(f"stage {stage!r} residual/gate row counts must match")
        if residuals[stage].device != prediction.device or gates[stage].device != prediction.device:
            raise ValueError(f"stage {stage!r} values must use prediction device")
        if stage_supports is not None:
            support = stage_supports[stage]
            if support.device != prediction.device or support.shape != (gate_rows,):
                raise ValueError(f"stage_supports[{stage!r}] rows/device do not match stage output")
    residual = _stage_term(
        residuals, "residual", prediction, None, observation_support, prediction
    )
    gate = _stage_term(
        gates, "gate", prediction, stage_supports, observation_support, prediction
    )
    pbr_rows = owned_output_mask
    pbr = (
        (prediction[pbr_rows, 3:6] - original[pbr_rows, 3:6]).float().abs().mean()
        if bool(pbr_rows.any())
        else zero_anchor
    )
    terms = {
        "rgb": rgb,
        "gradient": gradient,
        "outside_support": outside_support,
        "residual": residual,
        "gate": gate,
        "pbr": pbr,
    }
    total = zero_anchor
    for name, value in terms.items():
        total = total + value * float(weights[f"{name}_weight"])
    return {"loss": total, **terms}


__all__ = ["compute_decoder_observation_losses"]
