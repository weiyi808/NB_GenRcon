"""Losses for observation-guided sparse texture refinement."""

from __future__ import annotations

from math import isfinite

import torch

from genrecon.models.observation_texture import ObservationTextureOutput


def _masked_charbonnier(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.dtype != torch.bool or mask.ndim != 1 or mask.shape[0] != values.shape[0]:
        raise ValueError("mask must be bool and match the first value dimension")
    selected = values[mask]
    if selected.numel() == 0:
        return values.sum() * 0.0
    epsilon = 1e-3
    return (torch.sqrt(selected.square() + epsilon**2) - epsilon).mean()


def _loss_weight(value: float, name: str) -> float:
    resolved = float(value)
    if not isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return resolved


def compute_observation_texture_losses(
    output: ObservationTextureOutput,
    target_rgb: torch.Tensor,
    target_mask: torch.Tensor,
    edges: torch.Tensor,
    generated_rgb: torch.Tensor,
    *,
    rgb_weight: float,
    gradient_weight: float,
    gate_weight: float,
    preserve_weight: float,
) -> dict[str, torch.Tensor]:
    """Compute supervised detail and generated-texture preservation terms."""
    if not isinstance(output, ObservationTextureOutput):
        raise ValueError("output must be an ObservationTextureOutput")
    point_count = output.final_rgb.shape[0]
    for name, value in (
        ("target_rgb", target_rgb),
        ("generated_rgb", generated_rgb),
    ):
        if value.shape != (point_count, 3) or not value.is_floating_point():
            raise ValueError(f"{name} must be floating with shape (P, 3)")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must contain only finite values")
    if target_mask.dtype != torch.bool or target_mask.shape != (point_count,):
        raise ValueError("target_mask must be bool with shape (P,)")
    if edges.dtype != torch.int64 or edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("edges must be int64 with shape (E, 2)")
    if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= point_count):
        raise ValueError("edges contain indices outside the point array")
    if output.replacement_gate.shape != (point_count, 1):
        raise ValueError("replacement_gate must have shape (P, 1)")
    if output.observation_mask.ndim != 2 or output.observation_mask.shape[0] != point_count:
        raise ValueError("observation_mask must have shape (P, V)")

    rgb = _masked_charbonnier(output.final_rgb - target_rgb, target_mask)
    if edges.shape[0]:
        predicted_edges = output.final_rgb[edges[:, 1]] - output.final_rgb[
            edges[:, 0]
        ]
        target_edges = target_rgb[edges[:, 1]] - target_rgb[edges[:, 0]]
        edge_mask = target_mask[edges].all(dim=1)
        gradient = _masked_charbonnier(
            predicted_edges - target_edges, edge_mask
        )
    else:
        gradient = output.final_rgb.sum() * 0.0

    support = output.observation_mask.any(dim=1)
    unsupported = ~support
    if bool(unsupported.any()):
        gate = output.replacement_gate[unsupported].abs().mean()
        preserve = (
            output.final_rgb[unsupported] - generated_rgb[unsupported]
        ).abs().mean()
    else:
        gate = output.replacement_gate.sum() * 0.0
        preserve = output.final_rgb.sum() * 0.0

    weights = {
        "rgb": _loss_weight(rgb_weight, "rgb_weight"),
        "gradient": _loss_weight(gradient_weight, "gradient_weight"),
        "gate": _loss_weight(gate_weight, "gate_weight"),
        "preserve": _loss_weight(preserve_weight, "preserve_weight"),
    }
    loss = (
        weights["rgb"] * rgb
        + weights["gradient"] * gradient
        + weights["gate"] * gate
        + weights["preserve"] * preserve
    )
    return {
        "loss": loss,
        "rgb": rgb,
        "gradient": gradient,
        "gate": gate,
        "preserve": preserve,
    }
