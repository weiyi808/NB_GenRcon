"""Frozen texture decoder with trainable multi-view observation adapters."""

from __future__ import annotations

import hashlib
import io
import os
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn as nn

from genrecon.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
from genrecon.modules import sparse as sp
from genrecon.observation_texture.decoder_cache import (
    DecoderObservationRecord,
    ObservationPyramidCache,
)
from genrecon.observation_texture.pyramid import (
    SupportedReductionPlan,
    build_supported_reduction_plan,
    reduce_supported_features,
)


class DecoderInjectionOutput(NamedTuple):
    """Decoder output plus live diagnostics consumed by training losses.

    ``residuals`` and ``gates`` intentionally retain autograd history, while
    ``support`` retains the runtime mask. Callers own these references and
    should use detached summaries for logging rather than retaining them past
    the backward pass.
    """

    output: sp.SparseTensor
    residuals: dict[str, torch.Tensor]
    gates: dict[str, torch.Tensor]
    support: dict[str, torch.Tensor]


@dataclass
class ObservationStage:
    coords: torch.Tensor
    features: torch.Tensor
    support: torch.Tensor
    counts: torch.Tensor
    reduction_plans: dict[str, SupportedReductionPlan]


@dataclass
class _ObservationRuntime:
    stages: dict[str, ObservationStage]


@dataclass
class _PlanCacheEntry:
    """Bounded, non-persistent cache of detached topology mappings and plans."""

    key: tuple[Any, ...]
    stage_coords: dict[str, torch.Tensor]
    parent_indices: dict[str, torch.Tensor]
    plans: dict[str, SupportedReductionPlan]
    contract: tuple[Any, ...]


_SHARED_TRUSTED_PLAN_CACHE: _PlanCacheEntry | None = None


def _tensor_signature(value: torch.Tensor) -> tuple[Any, ...]:
    storage = value.untyped_storage()
    device = value.device
    return (
        int(storage._cdata),
        int(value.data_ptr()),
        int(value.storage_offset()),
        tuple(int(item) for item in value.stride()),
        device.type,
        device.index,
        value.dtype,
        tuple(int(item) for item in value.shape),
        int(value._version),
    )


def _tensor_structure(value: torch.Tensor) -> tuple[Any, ...]:
    device = value.device
    return (
        tuple(int(item) for item in value.shape),
        value.dtype,
        device.type,
        device.index,
        int(value.shape[0]) if value.ndim else 1,
    )


def _pyramid_structure_contract(
    pyramid: ObservationPyramidCache,
) -> tuple[Any, ...]:
    return (
        ("final", _tensor_structure(pyramid.final.coords)),
        tuple(
            (stage, _tensor_structure(pyramid.stage_coords[stage]))
            for stage in ("256", "128", "64")
        ),
        tuple(
            (name, _tensor_structure(pyramid.parent_indices[name]))
            for name in ("64_to_128", "128_to_256")
        ),
    )


def _runtime_topology_key(
    latent: sp.SparseTensor,
    guide_subs: list[sp.SparseTensor] | tuple[sp.SparseTensor, ...],
    pyramid: ObservationPyramidCache,
    original_output: sp.SparseTensor,
) -> tuple[Any, ...]:
    return (
        id(pyramid),
        _tensor_signature(latent.coords),
        tuple((id(guide), _tensor_signature(guide.coords)) for guide in guide_subs),
        tuple((stage, _tensor_signature(pyramid.stage_coords[stage])) for stage in ("256", "128", "64")),
        ("final", _tensor_signature(pyramid.final.coords)),
        tuple(
            (name, _tensor_signature(pyramid.parent_indices[name]))
            for name in ("64_to_128", "128_to_256")
        ),
        _tensor_signature(original_output.coords),
    )


def _trusted_runtime_topology_key(
    token: str,
    latent: sp.SparseTensor,
    guide_subs: list[sp.SparseTensor] | tuple[sp.SparseTensor, ...],
    pyramid: ObservationPyramidCache,
    device: torch.device,
    enabled_stages: tuple[str, ...],
) -> tuple[Any, ...]:
    return (
        "trusted",
        token,
        device.type,
        device.index,
        enabled_stages,
        _tensor_structure(latent.coords),
        tuple(_tensor_structure(guide.coords) for guide in guide_subs),
        _pyramid_structure_contract(pyramid),
    )


def _validate_runtime_pyramid(pyramid: ObservationPyramidCache) -> None:
    """Apply cache validation while allowing a valid all-false runtime mask."""
    if pyramid.final.coords.device.type != "cpu":
        _validate_runtime_pyramid_on_device(pyramid)
        return
    try:
        pyramid.validate()
        return
    except ValueError as exc:
        if "observation_mask must contain an observed point" not in str(exc):
            raise
    mask = pyramid.final.observation_mask
    if not isinstance(mask, torch.Tensor) or mask.ndim != 2 or mask.shape[1] == 0:
        raise ValueError("observation_mask must have at least one view")
    if bool(mask.any()):
        raise ValueError("observation_mask validation failed")
    validation_mask = torch.zeros_like(mask)
    validation_mask[0, 0] = True
    validation_final = replace(pyramid.final, observation_mask=validation_mask)
    ObservationPyramidCache(
        final=validation_final,
        stage_coords=pyramid.stage_coords,
        parent_indices=pyramid.parent_indices,
    ).validate()


def _validate_runtime_pyramid_on_device(pyramid: ObservationPyramidCache) -> None:
    """Validate a moved cache without forcing device tensors through the CPU."""
    stages = ("256", "128", "64")
    parent_keys = ("64_to_128", "128_to_256")
    if set(pyramid.stage_coords) != set(stages):
        raise ValueError(f"stage_coords must have exact stage keys {stages}")
    if set(pyramid.parent_indices) != set(parent_keys):
        raise ValueError(f"parent_indices must have exact keys {parent_keys}")

    def validate_coords(name: str, coords: torch.Tensor) -> int:
        if not isinstance(coords, torch.Tensor) or coords.ndim != 2 or tuple(coords.shape[1:]) != (4,):
            raise ValueError(f"{name} must have shape (P, 4)")
        if coords.dtype != torch.int32 or coords.device != pyramid.final.coords.device:
            raise ValueError(f"{name} must use the runtime device and torch.int32")
        if not bool(torch.all(coords[:, 0] == 0)):
            raise ValueError(f"{name} batch coordinates must all be zero")
        count = int(coords.shape[0])
        if count == 0 or int(torch.unique(coords, dim=0).shape[0]) != count:
            raise ValueError(f"{name} coordinates must be non-empty and unique")
        return count

    final = pyramid.final
    point_count = validate_coords("final.coords", final.coords)
    stage_sizes = {stage: validate_coords(f"stage_coords[{stage!r}]", pyramid.stage_coords[stage]) for stage in stages}
    if not torch.equal(final.coords, pyramid.stage_coords["64"]):
        raise ValueError("final.coords must equal stage_coords['64'] row-for-row")
    runtime_device = final.coords.device
    tensor_specs = {
        "generated_rgb": (final.generated_rgb, (point_count, 3)),
        "target_rgb": (final.target_rgb, (point_count, 3)),
        "observed_rgb": (final.observed_rgb, (point_count, -1, 3)),
        "reliability": (final.reliability, (point_count, -1, 4)),
        "observation_mask": (final.observation_mask, (point_count, -1)),
        "target_mask": (final.target_mask, (point_count,)),
        "camera_ids": (final.camera_ids, (-1,)),
    }
    for name, (value, shape) in tensor_specs.items():
        if not isinstance(value, torch.Tensor) or value.device != runtime_device:
            raise ValueError(f"{name} must use the runtime device")
        if len(shape) != value.ndim or any(expected >= 0 and int(actual) != expected for actual, expected in zip(value.shape, shape)):
            raise ValueError(f"{name} has an invalid shape")
    if final.observation_mask.dtype is not torch.bool or final.target_mask.dtype is not torch.bool:
        raise ValueError("observation and target masks must be bool tensors")
    if final.edges.dtype is not torch.int64 or final.edges.ndim != 2 or final.edges.shape[1] != 2:
        raise ValueError("edges must be int64 with shape (E, 2)")
    if final.edges.device != runtime_device:
        raise ValueError("edges must use the runtime device")
    if final.edges.numel() and (bool((final.edges < 0).any()) or bool((final.edges >= point_count).any())):
        raise ValueError("edges contain point indices outside coords")
    if final.camera_ids.dtype is not torch.int32:
        raise ValueError("camera_ids must use torch.int32")
    if not all(bool(torch.isfinite(value).all()) for value in (final.generated_rgb, final.observed_rgb, final.reliability, final.target_rgb)):
        raise ValueError("runtime observation values must be finite")
    for name, expected_child, expected_parent in (
        ("64_to_128", stage_sizes["64"], stage_sizes["128"]),
        ("128_to_256", stage_sizes["128"], stage_sizes["256"]),
    ):
        values = pyramid.parent_indices[name]
        if values.device != runtime_device or values.dtype is not torch.int64 or values.ndim != 1 or int(values.shape[0]) != expected_child:
            raise ValueError(f"parent_indices[{name!r}] has invalid runtime shape/device")
        if values.numel() and (bool((values < 0).any()) or bool((values >= expected_parent).any())):
            raise ValueError(f"parent_indices[{name!r}] contain invalid parent indices")


def _validate_enabled_stages(enabled_stages: Any) -> tuple[str, ...]:
    if not isinstance(enabled_stages, (list, tuple)):
        raise ValueError("enabled_stages must be one of [64], [128, 64], [256, 128, 64]")
    if any(type(stage) is not int for stage in enabled_stages):
        raise ValueError("enabled_stages must contain integer stage channel values")
    stages = tuple(str(stage) for stage in enabled_stages)
    valid = (("64",), ("128", "64"), ("256", "128", "64"))
    if stages not in valid:
        raise ValueError(
            "enabled_stages must be one of [64], [128, 64], [256, 128, 64]"
        )
    return stages


class ObservationStageAdapter(nn.Module):
    """Add a zero-initialized, support-gated residual at one decoder stage."""

    def __init__(
        self,
        observation_channels: int,
        decoder_channels: int,
        hidden_channels: int,
    ) -> None:
        super().__init__()
        if min(observation_channels, decoder_channels, hidden_channels) <= 0:
            raise ValueError("adapter channel counts must be positive")
        self.observation_norm = nn.LayerNorm(observation_channels)
        self.hidden_projection = nn.Linear(observation_channels, hidden_channels)
        self.activation = nn.SiLU()
        self.projection = nn.Linear(hidden_channels, decoder_channels)
        self.gate = nn.Linear(decoder_channels + observation_channels, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.last_residual: torch.Tensor | None = None
        self.last_gate: torch.Tensor | None = None

    def _compute(
        self,
        hidden: sp.SparseTensor,
        observation_features: torch.Tensor,
        support: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(hidden, sp.SparseTensor):
            raise TypeError("hidden must be a SparseTensor")
        if observation_features.ndim != 2 or observation_features.shape[0] != hidden.feats.shape[0]:
            raise ValueError("observation_features must align with hidden rows")
        if support.dtype != torch.bool or support.shape != (hidden.feats.shape[0],):
            raise ValueError("support must be a bool vector aligned with hidden rows")

        observation_dtype = self.observation_norm.weight.dtype
        observation = observation_features.to(
            device=hidden.feats.device, dtype=observation_dtype
        )
        normalized = self.observation_norm(observation)
        residual = self.projection(self.activation(self.hidden_projection(normalized)))
        decoder_for_gate = hidden.feats.to(dtype=self.gate.weight.dtype)
        gate_input = torch.cat((decoder_for_gate, observation), dim=-1)
        gate = torch.sigmoid(self.gate(gate_input))
        gate = gate * support.to(device=gate.device, dtype=gate.dtype).unsqueeze(1)
        return residual, gate

    def apply(
        self,
        hidden: sp.SparseTensor,
        observation_features: torch.Tensor,
        support: torch.Tensor,
    ) -> tuple[sp.SparseTensor, torch.Tensor, torch.Tensor]:
        residual, gate = self._compute(hidden, observation_features, support)
        self.last_residual = residual
        self.last_gate = gate
        updated = hidden.feats + residual.to(hidden.feats.dtype) * gate.to(hidden.feats.dtype)
        return hidden.replace(updated), residual, gate

    def forward(
        self,
        hidden: sp.SparseTensor,
        observation_features: torch.Tensor,
        support: torch.Tensor,
    ) -> sp.SparseTensor:
        return self.apply(hidden, observation_features, support)[0]


class MultiScaleObservationInjector(nn.Module):
    """Trainable view encoder and transient runtime stage adapters."""

    def __init__(
        self,
        enabled_stages: list[int | str] | tuple[int | str, ...],
        observation_channels: int = 128,
        hidden_channels: int = 128,
    ) -> None:
        super().__init__()
        self.enabled_stages = _validate_enabled_stages(enabled_stages)
        if observation_channels <= 0 or hidden_channels <= 0:
            raise ValueError("observation_channels and hidden_channels must be positive")
        self.observation_channels = int(observation_channels)
        self.hidden_channels = int(hidden_channels)
        self.view_encoder = nn.Sequential(
            nn.Linear(14, observation_channels),
            nn.SiLU(),
            nn.Linear(observation_channels, observation_channels),
            nn.SiLU(),
        )
        self.view_score = nn.Linear(observation_channels, 1)
        self.adapters = nn.ModuleDict(
            {
                stage: ObservationStageAdapter(
                    observation_channels,
                    int(stage),
                    hidden_channels,
                )
                for stage in self.enabled_stages
            }
        )
        self._runtime: _ObservationRuntime | None = None
        self._residuals: dict[str, torch.Tensor] = {}
        self._gates: dict[str, torch.Tensor] = {}
        self._support: dict[str, torch.Tensor] = {}
        self._plan_cache: _PlanCacheEntry | None = None
        self._validated_pyramid_key: tuple[Any, ...] | None = None
        self._topology_key: tuple[Any, ...] | None = None
        self._validated_stage_metadata: dict[str, tuple[Any, ...]] = {}
        self._trusted_topology_validated = False
        self._trusted_token: str | None = None
        self._validated_pyramid_identity: int | None = None
        self._validated_final_coords_signature: tuple[Any, ...] | None = None

    def clear_plan_cache(self) -> None:
        """Drop cached detached mappings and force topology validation next bind."""
        global _SHARED_TRUSTED_PLAN_CACHE
        self._plan_cache = None
        if _SHARED_TRUSTED_PLAN_CACHE is not None and self._trusted_token is not None:
            _SHARED_TRUSTED_PLAN_CACHE = None
        self._validated_pyramid_key = None
        self._topology_key = None
        self._validated_stage_metadata.clear()
        self._trusted_topology_validated = False
        self._trusted_token = None
        self._validated_pyramid_identity = None
        self._validated_final_coords_signature = None

    def _plan_cache_key(
        self, pyramid: ObservationPyramidCache, device: torch.device
    ) -> tuple[Any, ...]:
        if self._trusted_token is not None:
            return (
                "trusted",
                self._trusted_token,
                device.type,
                device.index,
                self.enabled_stages,
            )
        return (
            id(pyramid),
            device.type,
            device.index,
            tuple((stage, _tensor_signature(pyramid.stage_coords[stage])) for stage in ("256", "128", "64")),
            tuple(
                (name, _tensor_signature(pyramid.parent_indices[name]))
                for name in ("64_to_128", "128_to_256")
            ),
            _tensor_signature(pyramid.final.coords),
        )

    def _get_plan_cache(
        self, pyramid: ObservationPyramidCache, device: torch.device
    ) -> _PlanCacheEntry:
        global _SHARED_TRUSTED_PLAN_CACHE
        key = self._plan_cache_key(pyramid, device)
        contract = _pyramid_structure_contract(pyramid)
        if self._trusted_token is not None:
            shared = _SHARED_TRUSTED_PLAN_CACHE
            if shared is not None and shared.key == key:
                if shared.contract != contract:
                    raise ValueError("trusted topology structure is incompatible")
                self._plan_cache = shared
                return shared
        if self._plan_cache is not None and self._plan_cache.key == key:
            if self._plan_cache.contract != contract:
                raise ValueError("topology structure is incompatible")
            return self._plan_cache

        stage_coords = {
            stage: pyramid.stage_coords[stage].detach().to(device=device).contiguous()
            for stage in ("256", "128", "64")
        }
        parent_indices = {
            name: pyramid.parent_indices[name].detach().to(device=device).contiguous()
            for name in ("64_to_128", "128_to_256")
        }
        plans: dict[str, SupportedReductionPlan] = {}
        if "128" in self.enabled_stages:
            plans["64_to_128"] = build_supported_reduction_plan(
                parent_indices["64_to_128"],
                int(stage_coords["128"].shape[0]),
                validate=True,
            )
        if "256" in self.enabled_stages:
            plans["128_to_256"] = build_supported_reduction_plan(
                parent_indices["128_to_256"],
                int(stage_coords["256"].shape[0]),
                validate=True,
            )
        self._plan_cache = _PlanCacheEntry(
            key, stage_coords, parent_indices, plans, contract
        )
        if self._trusted_token is not None:
            _SHARED_TRUSTED_PLAN_CACHE = self._plan_cache
        return self._plan_cache

    def _trusted_cache_hit(
        self, pyramid: ObservationPyramidCache, device: torch.device
    ) -> bool:
        if self._trusted_token is None:
            return False
        global _SHARED_TRUSTED_PLAN_CACHE
        key = self._plan_cache_key(pyramid, device)
        shared = _SHARED_TRUSTED_PLAN_CACHE
        if shared is None or shared.key != key:
            return False
        if shared.contract != _pyramid_structure_contract(pyramid):
            raise ValueError("trusted topology structure is incompatible")
        return True

    def _build_runtime(
        self,
        pyramid: ObservationPyramidCache,
        device: torch.device,
    ) -> _ObservationRuntime:
        cached = self._get_plan_cache(pyramid, device)
        final = pyramid.final
        view_dtype = self.view_encoder[0].weight.dtype
        generated = final.generated_rgb.to(device=device, dtype=view_dtype)
        observed = final.observed_rgb.to(device=device, dtype=view_dtype)
        reliability = final.reliability.to(device=device, dtype=view_dtype)
        mask = final.observation_mask.to(device=device)
        generated_by_view = generated[:, None, :].expand_as(observed)
        view_input = torch.cat(
            (
                generated_by_view,
                observed,
                observed - generated_by_view,
                reliability,
                mask.unsqueeze(-1).to(dtype=view_dtype),
            ),
            dim=-1,
        )
        encoded = self.view_encoder(view_input)
        scores = self.view_score(encoded).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1) * mask.to(scores.dtype)
        denominator = weights.sum(dim=1, keepdim=True)
        weights = torch.where(
            denominator > 0,
            weights / denominator.clamp_min(torch.finfo(weights.dtype).eps),
            torch.zeros_like(weights),
        )
        features = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        support = mask.any(dim=1)
        features = torch.where(support.unsqueeze(1), features, torch.zeros_like(features))
        counts = support.to(torch.int32)
        stages: dict[str, ObservationStage] = {
            "64": ObservationStage(
                coords=cached.stage_coords["64"],
                features=features,
                support=support,
                counts=counts,
                reduction_plans={},
            )
        }

        stage_order = (("64", "128", "64_to_128"), ("128", "256", "128_to_256"))
        for child_stage, parent_stage, mapping_key in stage_order:
            if parent_stage not in self.enabled_stages:
                continue
            child = stages[child_stage]
            parent_coords = cached.stage_coords[parent_stage]
            parent_indices = cached.parent_indices[mapping_key]
            plan = cached.plans[mapping_key]
            reduced, reduced_support, reduced_counts = reduce_supported_features(
                child.features,
                child.support,
                parent_indices,
                int(parent_coords.shape[0]),
                validate=False,
                plan=plan,
            )
            stages[parent_stage] = ObservationStage(
                coords=parent_coords,
                features=reduced,
                support=reduced_support,
                counts=reduced_counts,
                reduction_plans={mapping_key: plan},
            )
        return _ObservationRuntime(stages=stages)

    def bind(
        self,
        pyramid: ObservationPyramidCache,
        device: torch.device,
        topology_key: tuple[Any, ...],
    ) -> bool:
        if not isinstance(pyramid, ObservationPyramidCache):
            raise TypeError("pyramid must be an ObservationPyramidCache")
        self._trusted_token = (
            topology_key[1] if topology_key and topology_key[0] == "trusted" else None
        )
        final_coords_signature = _tensor_signature(pyramid.final.coords)
        if (
            self._trusted_token is None
            and self._validated_pyramid_identity == id(pyramid)
            and self._validated_final_coords_signature != final_coords_signature
        ):
            raise ValueError("final.coords topology storage or version changed")
        trusted_hit = self._trusted_cache_hit(pyramid, device)
        self._trusted_topology_validated = trusted_hit
        if self._topology_key != topology_key:
            self._topology_key = topology_key
            self._validated_stage_metadata.clear()
        if not trusted_hit and self._validated_pyramid_key != topology_key:
            _validate_runtime_pyramid(pyramid)
            self._validated_pyramid_key = topology_key
        self.clear()
        self._runtime = self._build_runtime(pyramid, device)
        if self._trusted_token is None:
            self._validated_pyramid_identity = id(pyramid)
            self._validated_final_coords_signature = final_coords_signature
        return trusted_hit

    def _alignment(
        self,
        stage: str,
        hidden_coords: torch.Tensor,
        cached_coords: torch.Tensor,
    ) -> torch.Tensor:
        metadata = (
            self._topology_key,
            tuple(int(item) for item in hidden_coords.shape),
            hidden_coords.dtype,
            hidden_coords.device.type,
            hidden_coords.device.index,
        )
        cached_metadata = (
            tuple(int(item) for item in cached_coords.shape),
            cached_coords.dtype,
            cached_coords.device.type,
            cached_coords.device.index,
        )
        if metadata[1:] != cached_metadata:
            raise ValueError("stage coordinates must match row-for-row")
        if self._trusted_topology_validated:
            self._validated_stage_metadata[stage] = metadata
            return torch.arange(hidden_coords.shape[0], device=hidden_coords.device)
        if self._validated_stage_metadata.get(stage) == metadata:
            return torch.arange(hidden_coords.shape[0], device=hidden_coords.device)
        if (
            hidden_coords.ndim != 2
            or cached_coords.ndim != 2
            or hidden_coords.shape != cached_coords.shape
            or hidden_coords.dtype != cached_coords.dtype
            or hidden_coords.device != cached_coords.device
        ):
            raise ValueError("stage coordinates must match row-for-row")
        if not torch.equal(hidden_coords, cached_coords):
            raise ValueError("stage coordinates must match row-for-row")
        self._validated_stage_metadata[stage] = metadata
        return torch.arange(hidden_coords.shape[0], device=hidden_coords.device)

    def inject(self, stage: str, hidden: sp.SparseTensor) -> sp.SparseTensor:
        if not isinstance(hidden, sp.SparseTensor):
            raise TypeError("hidden must be a SparseTensor")
        stage = str(stage)
        if stage not in self.enabled_stages:
            return hidden
        if self._runtime is None:
            raise RuntimeError("observation injector is not bound to a runtime pyramid")
        runtime_stage = self._runtime.stages[stage]
        order = self._alignment(stage, hidden.coords, runtime_stage.coords)
        observation = runtime_stage.features[order]
        support = runtime_stage.support[order]
        adapted, residual, gate = self.adapters[stage].apply(hidden, observation, support)
        self._residuals[stage] = residual
        self._gates[stage] = gate
        self._support[stage] = support
        return adapted

    def diagnostics(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        return dict(self._residuals), dict(self._gates), dict(self._support)

    def clear(self) -> None:
        self._runtime = None
        self._residuals.clear()
        self._gates.clear()
        self._support.clear()
        for adapter in self.adapters.values():
            adapter.last_residual = None
            adapter.last_gate = None


def _read_checkpoint_bytes(path: Path) -> bytes:
    if path.is_symlink():
        raise ValueError("decoder checkpoint must not be a symlink")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ValueError(f"decoder checkpoint cannot be opened: {path}") from exc
    try:
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("decoder checkpoint must be a regular file")
            payload = stream.read()
            after = os.fstat(stream.fileno())
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        raise
    identity = (before.st_dev, before.st_ino)
    if (
        identity != (after.st_dev, after.st_ino)
        or before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or after.st_size != len(payload)
    ):
        raise ValueError("decoder checkpoint changed while being read")
    try:
        path_stat = path.stat(follow_symlinks=False)
    except OSError as exc:
        raise ValueError("decoder checkpoint disappeared while being read") from exc
    if not stat.S_ISREG(path_stat.st_mode) or (path_stat.st_dev, path_stat.st_ino) != identity:
        raise ValueError("decoder checkpoint path changed while being read")
    return payload


def _load_decoder_state(payload: bytes, suffix: str) -> dict[str, torch.Tensor]:
    if suffix == ".safetensors":
        try:
            from safetensors.torch import load
        except ImportError as exc:
            raise ValueError("safetensors support is unavailable") from exc
        state = load(payload)
    elif suffix == ".pt":
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    else:
        raise ValueError("decoder_checkpoint must be a local .pt or .safetensors file")
    if isinstance(state, dict) and set(state) == {"state_dict"}:
        state = state["state_dict"]
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ValueError("decoder checkpoint must contain an exact tensor state_dict")
    return state


def _as_observation_pyramid(pyramid: Any) -> ObservationPyramidCache:
    if isinstance(pyramid, ObservationPyramidCache):
        return pyramid
    if isinstance(pyramid, dict):
        final = pyramid.get("final")
        stage_coords = pyramid.get("stage_coords")
        parent_indices = pyramid.get("parent_indices")
    else:
        final = getattr(pyramid, "final", None)
        stage_coords = getattr(pyramid, "stage_coords", None)
        parent_indices = getattr(pyramid, "parent_indices", None)
    if isinstance(final, dict):
        required = (
            "coords",
            "generated_rgb",
            "observed_rgb",
            "reliability",
            "observation_mask",
        )
        missing = [name for name in required if name not in final]
        if missing:
            raise TypeError(f"pyramid final mapping is missing fields: {missing}")
        point_count = int(final["coords"].shape[0])
        view_count = int(final["observed_rgb"].shape[1])
        final = DecoderObservationRecord(
            coords=final["coords"],
            generated_rgb=final["generated_rgb"],
            observed_rgb=final["observed_rgb"],
            reliability=final["reliability"],
            observation_mask=final["observation_mask"],
            target_rgb=final.get("target_rgb", final["generated_rgb"]),
            target_mask=final.get(
                "target_mask", torch.ones(point_count, dtype=torch.bool)
            ),
            edges=final.get("edges", torch.empty((0, 2), dtype=torch.int64)),
            camera_ids=final.get(
                "camera_ids", torch.arange(view_count, dtype=torch.int32)
            ),
        )
    if not isinstance(final, DecoderObservationRecord):
        raise TypeError("pyramid must contain a DecoderObservationRecord final record")
    return ObservationPyramidCache(final, stage_coords, parent_indices)


class ObservationInjectedTextureDecoder(nn.Module):
    """Frozen decoder wrapper with trainable observation injection modules."""

    def __init__(
        self,
        decoder_args: dict[str, Any],
        decoder_checkpoint: str,
        decoder_checkpoint_sha256: str,
        enabled_stages: list[int | str] | tuple[int | str, ...],
        observation_channels: int = 128,
        hidden_channels: int = 128,
    ) -> None:
        super().__init__()
        if not isinstance(decoder_args, dict):
            raise ValueError("decoder_args must be a dictionary")
        if not isinstance(decoder_checkpoint, (str, Path)):
            raise ValueError("decoder_checkpoint must be a local path")
        path = Path(decoder_checkpoint)
        payload = _read_checkpoint_bytes(path)
        actual_digest = hashlib.sha256(payload).hexdigest()
        if actual_digest != decoder_checkpoint_sha256:
            raise ValueError("decoder checkpoint digest mismatch")
        decoder = SparseUnetVaeDecoder(**decoder_args)
        state = _load_decoder_state(payload, path.suffix)
        incompatible = decoder.load_state_dict(state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError(
                "decoder checkpoint keys do not exactly match: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        self.decoder = decoder
        self.injector = MultiScaleObservationInjector(
            enabled_stages, observation_channels, hidden_channels
        )
        self._validated_output_topology_key: tuple[Any, ...] | None = None
        self._validated_decoded_topology_key: tuple[Any, ...] | None = None
        self._validated_decoded_metadata: tuple[Any, ...] | None = None
        self._freeze_decoder()

    @classmethod
    def from_decoder(
        cls,
        decoder: nn.Module,
        enabled_stages: list[int | str] | tuple[int | str, ...],
        observation_channels: int = 128,
        hidden_channels: int = 128,
    ) -> "ObservationInjectedTextureDecoder":
        if not isinstance(decoder, nn.Module):
            raise TypeError("decoder must be an nn.Module")
        model = object.__new__(cls)
        nn.Module.__init__(model)
        model.decoder = decoder
        model.injector = MultiScaleObservationInjector(
            enabled_stages, observation_channels, hidden_channels
        )
        model._validated_output_topology_key = None
        model._validated_decoded_topology_key = None
        model._validated_decoded_metadata = None
        model._freeze_decoder()
        return model

    def _freeze_decoder(self) -> None:
        for parameter in self.decoder.parameters():
            parameter.requires_grad_(False)
        self.decoder.eval()

    def train(self, mode: bool = True) -> "ObservationInjectedTextureDecoder":
        super().train(mode)
        self.decoder.eval()
        return self

    @staticmethod
    def _validate_sparse(name: str, value: Any) -> None:
        if not isinstance(value, sp.SparseTensor):
            raise TypeError(f"{name} must be a SparseTensor")

    def forward(
        self,
        latent: sp.SparseTensor,
        guide_subs: list[sp.SparseTensor] | tuple[sp.SparseTensor, ...],
        pyramid: ObservationPyramidCache,
        original_output: sp.SparseTensor,
        topology_token: str | None = None,
    ) -> DecoderInjectionOutput:
        """Decode with observation injection and transient runtime bindings.

        ``topology_token`` may skip value-level topology checks only when it is
        a verified immutable cache digest supplied by the caller.
        """
        try:
            if topology_token is not None and not isinstance(topology_token, str):
                raise TypeError("topology_token must be a string or None")
            if topology_token == "":
                topology_token = None
            self._validate_sparse("latent", latent)
            if not isinstance(guide_subs, (list, tuple)) or len(guide_subs) != 4:
                raise TypeError("guide_subs must contain exactly four SparseTensors")
            for index, guide in enumerate(guide_subs):
                self._validate_sparse(f"guide_subs[{index}]", guide)
            self._validate_sparse("original_output", original_output)
            pyramid = _as_observation_pyramid(pyramid)
            if topology_token is None:
                topology_key = _runtime_topology_key(
                    latent, guide_subs, pyramid, original_output
                )
            else:
                topology_key = _trusted_runtime_topology_key(
                    topology_token,
                    latent,
                    guide_subs,
                    pyramid,
                    latent.device,
                    self.injector.enabled_stages,
                )
            trusted_cache_hit = self.injector.bind(
                pyramid, latent.device, topology_key
            )
            final_coords = pyramid.final.coords.to(device=original_output.coords.device)
            if self._validated_output_topology_key != topology_key:
                if not trusted_cache_hit and not torch.equal(original_output.coords, final_coords):
                    raise ValueError("original output coordinates do not align with final stage coordinates")
                if trusted_cache_hit and (
                    _tensor_structure(original_output.coords)
                    != _tensor_structure(final_coords)
                ):
                    raise ValueError("trusted topology output coordinate structure changed")
                self._validated_output_topology_key = topology_key
            if original_output.feats.ndim != 2 or original_output.feats.shape[1] != 6:
                raise ValueError("original_output must have exactly six channels")
            decoded = self.decoder(
                latent,
                guide_subs=guide_subs,
                feature_injector=self.injector,
            )
            if not isinstance(decoded, sp.SparseTensor):
                raise TypeError("decoder must return a SparseTensor")
            decoded_metadata = (
                tuple(int(item) for item in decoded.coords.shape),
                decoded.coords.dtype,
                decoded.coords.device.type,
                decoded.coords.device.index,
            )
            if self._validated_decoded_topology_key != topology_key:
                if not trusted_cache_hit and not torch.equal(decoded.coords, final_coords):
                    raise ValueError("decoded output coordinates do not align with final stage coordinates")
                if trusted_cache_hit and (
                    _tensor_structure(decoded.coords) != _tensor_structure(final_coords)
                ):
                    raise ValueError("trusted topology decoded coordinate structure changed")
                self._validated_decoded_topology_key = topology_key
                self._validated_decoded_metadata = decoded_metadata
            elif decoded_metadata != self._validated_decoded_metadata:
                raise ValueError("decoded output coordinates metadata changed")
            if decoded.feats.ndim != 2 or decoded.feats.shape[1] < 6:
                raise ValueError("decoder output must contain at least six channels")
            normalized = decoded.replace(
                decoded.feats.to(dtype=original_output.feats.dtype) * 0.5 + 0.5
            )
            support = pyramid.final.observation_mask.to(
                device=normalized.feats.device
            ).any(dim=1)
            if support.shape[0] != normalized.feats.shape[0]:
                raise ValueError("observation support does not align with decoder output")
            original_features = original_output.feats.to(normalized.feats)
            base_rgb = torch.where(
                support.unsqueeze(1), normalized.feats[:, :3], original_features[:, :3]
            )
            output_features = torch.cat((base_rgb, original_features[:, 3:6]), dim=1)
            output = normalized.replace(output_features)
            residuals, gates, diagnostics_support = self.injector.diagnostics()
            return DecoderInjectionOutput(output, residuals, gates, diagnostics_support)
        finally:
            self.injector.clear()


__all__ = [
    "DecoderInjectionOutput",
    "ObservationStage",
    "ObservationStageAdapter",
    "MultiScaleObservationInjector",
    "ObservationInjectedTextureDecoder",
]
