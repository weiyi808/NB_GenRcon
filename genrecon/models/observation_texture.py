"""Learned fusion of registered observations with generated texture colors."""

from __future__ import annotations

from math import isfinite
from typing import NamedTuple

import torch
import torch.nn as nn


class ObservationTextureOutput(NamedTuple):
    final_rgb: torch.Tensor
    observed_rgb: torch.Tensor
    delta_rgb: torch.Tensor
    replacement_gate: torch.Tensor
    confidence: torch.Tensor
    view_weights: torch.Tensor
    observation_mask: torch.Tensor


class ObservationTextureRefiner(nn.Module):
    """Fuse per-voxel camera observations and predict a bounded correction."""

    def __init__(
        self,
        hidden_channels: int = 128,
        reliability_channels: int = 4,
        max_delta: float = 0.5,
    ) -> None:
        super().__init__()
        if isinstance(hidden_channels, bool) or int(hidden_channels) <= 0:
            raise ValueError("hidden_channels must be a positive integer")
        if isinstance(reliability_channels, bool) or int(reliability_channels) <= 0:
            raise ValueError("reliability_channels must be a positive integer")
        if not isfinite(float(max_delta)) or float(max_delta) <= 0.0:
            raise ValueError("max_delta must be positive and finite")

        self.hidden_channels = int(hidden_channels)
        self.reliability_channels = int(reliability_channels)
        self.max_delta = float(max_delta)
        view_channels = 9 + self.reliability_channels
        self.view_encoder = nn.Sequential(
            nn.Linear(view_channels, self.hidden_channels),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.hidden_channels),
            nn.SiLU(),
        )
        self.view_score = nn.Linear(self.hidden_channels, 1)
        head_channels = self.hidden_channels + 6
        self.delta_head = nn.Linear(head_channels, 3)
        self.gate_head = nn.Linear(head_channels, 1)
        self.confidence_head = nn.Linear(head_channels, 1)

        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -4.0)

    def _validate_inputs(
        self,
        generated_rgb: torch.Tensor,
        observed_rgb: torch.Tensor,
        reliability: torch.Tensor,
        observation_mask: torch.Tensor,
    ) -> None:
        named = {
            "generated_rgb": generated_rgb,
            "observed_rgb": observed_rgb,
            "reliability": reliability,
            "observation_mask": observation_mask,
        }
        for name, value in named.items():
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{name} must be a torch.Tensor")
        if generated_rgb.ndim != 2 or generated_rgb.shape[1] != 3:
            raise ValueError("generated_rgb must have shape (P, 3)")
        point_count = generated_rgb.shape[0]
        if observed_rgb.ndim != 3 or (
            observed_rgb.shape[0] != point_count or observed_rgb.shape[2] != 3
        ):
            raise ValueError("observed_rgb must have shape (P, V, 3)")
        expected_views = observed_rgb.shape[:2]
        if reliability.shape != (*expected_views, self.reliability_channels):
            raise ValueError(
                "reliability must have shape "
                f"(P, V, {self.reliability_channels})"
            )
        if observation_mask.shape != expected_views or observation_mask.dtype != torch.bool:
            raise ValueError("observation_mask must be bool with shape (P, V)")
        if not generated_rgb.is_floating_point() or not observed_rgb.is_floating_point():
            raise ValueError("RGB inputs must use floating-point dtypes")
        if not reliability.is_floating_point():
            raise ValueError("reliability must use a floating-point dtype")
        if not (
            generated_rgb.device == observed_rgb.device
            and observed_rgb.device == reliability.device
            and reliability.device == observation_mask.device
        ):
            raise ValueError("all inputs must share one device")
        for name in ("generated_rgb", "observed_rgb", "reliability"):
            if not bool(torch.isfinite(named[name]).all()):
                raise ValueError(f"{name} must contain only finite values")

    def forward(
        self,
        generated_rgb: torch.Tensor,
        observed_rgb: torch.Tensor,
        reliability: torch.Tensor,
        observation_mask: torch.Tensor,
    ) -> ObservationTextureOutput:
        self._validate_inputs(
            generated_rgb, observed_rgb, reliability, observation_mask
        )
        generated_by_view = generated_rgb[:, None, :].expand_as(observed_rgb)
        view_input = torch.cat(
            (
                generated_by_view,
                observed_rgb,
                observed_rgb - generated_by_view,
                reliability,
            ),
            dim=-1,
        )
        view_hidden = self.view_encoder(view_input)
        scores = self.view_score(view_hidden).squeeze(-1)
        scores = scores.masked_fill(
            ~observation_mask, torch.finfo(scores.dtype).min
        )
        weights = torch.softmax(scores, dim=1) * observation_mask.to(scores.dtype)
        denominator = weights.sum(dim=1, keepdim=True)
        weights = torch.where(
            denominator > 0,
            weights / denominator.clamp_min(torch.finfo(weights.dtype).eps),
            torch.zeros_like(weights),
        )

        fused_hidden = torch.sum(view_hidden * weights[..., None], dim=1)
        fused_observed = torch.sum(observed_rgb * weights[..., None], dim=1)
        head_input = torch.cat(
            (fused_hidden, generated_rgb, fused_observed), dim=-1
        )
        delta_rgb = torch.tanh(self.delta_head(head_input)) * self.max_delta
        support = observation_mask.any(dim=1, keepdim=True)
        gate = torch.sigmoid(self.gate_head(head_input)) * support.to(
            generated_rgb.dtype
        )
        confidence = torch.sigmoid(self.confidence_head(head_input)) * support.to(
            generated_rgb.dtype
        )
        final_rgb = torch.clamp(generated_rgb + gate * delta_rgb, 0.0, 1.0)
        return ObservationTextureOutput(
            final_rgb=final_rgb,
            observed_rgb=fused_observed,
            delta_rgb=delta_rgb,
            replacement_gate=gate,
            confidence=confidence,
            view_weights=weights,
            observation_mask=observation_mask,
        )
