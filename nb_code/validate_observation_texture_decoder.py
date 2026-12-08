"""Identity, zero-init, and backward smoke validation for decoder adapters."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate frozen decoder identity, zero-init injection, and gradient ownership."
    )
    parser.add_argument("--config", required=True, help="experiment JSON configuration")
    parser.add_argument("--cache-dir", required=True, help="verified decoder cache directory")
    parser.add_argument("--part-name", required=True, help="cache part, for example chunk_007")
    parser.add_argument("--output", required=True, help="atomic smoke JSON output path")
    parser.add_argument("--device", default="cuda", help="validation device")
    return parser


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _model_config(config: dict[str, Any]) -> dict[str, Any]:
    value = config.get("model")
    if value is None:
        value = config.get("models", {}).get("model")
    if not isinstance(value, dict):
        raise ValueError("config must contain a model mapping")
    args = value.get("args", value)
    if not isinstance(args, dict):
        raise ValueError("model args must be a mapping")
    return {key: item for key, item in args.items() if key not in {"name", "type"}}


def _loss_weights(config: dict[str, Any]) -> dict[str, float]:
    trainer = config.get("trainer", {})
    weights = trainer.get("loss_weights", config.get("loss_weights"))
    if weights is None:
        weights = {
            "rgb_weight": 1.0,
            "gradient_weight": 0.5,
            "outside_support_weight": 2.0,
            "residual_weight": 0.001,
            "gate_weight": 0.01,
            "pbr_weight": 10.0,
        }
    return dict(weights)


def audit_gradient_ownership(model: Any) -> dict[str, Any]:
    """Return measured gradient ownership/finite status without mutating the model."""
    import torch

    model = getattr(model, "module", model)
    decoder = getattr(model, "decoder", None)
    injector = getattr(model, "injector", None)
    if decoder is None or injector is None:
        raise ValueError("model must expose decoder and injector modules")
    injector_ids = {id(parameter) for parameter in injector.parameters()}
    decoder_trainable_parameters = sum(
        parameter.numel() for parameter in decoder.parameters() if parameter.requires_grad
    )
    decoder_grad_none = all(parameter.grad is None for parameter in decoder.parameters())
    non_injector_grad_none = all(
        parameter.grad is None
        for parameter in model.parameters()
        if id(parameter) not in injector_ids
    )
    injector_trainable = [
        parameter for parameter in injector.parameters() if parameter.requires_grad
    ]
    injector_finite_gradients = [
        parameter
        for parameter in injector_trainable
        if parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
    ]
    gradient_finite = all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )
    ownership = (
        decoder_grad_none
        and non_injector_grad_none
        and bool(injector_finite_gradients)
    )
    return {
        "gradient_ownership": ownership,
        "gradient_finite": gradient_finite,
        "decoder_grad_none": decoder_grad_none,
        "decoder_trainable_parameters": int(decoder_trainable_parameters),
        "injector_parameters_with_finite_gradients": len(injector_finite_gradients),
    }


def run_validation(
    args: argparse.Namespace,
    *,
    dataset_factory=None,
    model_factory=None,
) -> dict[str, Any]:
    import torch

    from genrecon.datasets.observation_texture_decoder_cache import (
        ObservationTextureDecoderCacheDataset,
    )
    from genrecon.models import ObservationInjectedTextureDecoder
    from genrecon.trainers.observation_texture_decoder import (
        ObservationTextureDecoderTrainer,
    )

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    dataset = (
        ObservationTextureDecoderCacheDataset(args.cache_dir)
        if dataset_factory is None
        else dataset_factory(args.cache_dir)
    )
    try:
        index = dataset._part_names.index(args.part_name)
    except ValueError as exc:
        raise ValueError(f"part is not present in verified dataset: {args.part_name}") from exc
    batch = dataset[index]
    device = torch.device(args.device)
    model = (
        ObservationInjectedTextureDecoder(**_model_config(config)).to(device)
        if model_factory is None
        else model_factory(config, device)
    )
    model.eval()

    gpu_batch = ObservationTextureDecoderTrainer._move_batch_to_device(batch, device)
    latent = gpu_batch["latent"]
    guides = tuple(guide.to(device) for guide in gpu_batch["guide_subs"])
    original = gpu_batch["original_output"]
    pyramid = ObservationTextureDecoderTrainer._pyramid_from_batch(gpu_batch)
    baseline_raw = model.decoder(latent, guide_subs=guides)
    baseline = baseline_raw.replace(baseline_raw.feats * 0.5 + 0.5)
    cached_baseline_max_abs = float((baseline.feats - original.feats).abs().max().cpu())

    zero = model(latent, guides, pyramid, original, topology_token=batch.get("topology_token"))
    zero_init_max_abs = float((zero.output.feats - baseline.feats).abs().max().cpu())
    audit = ObservationTextureDecoderTrainer.audit_parameter_partition(model)
    loss_weights = _loss_weights(config)
    terms, diagnostics = ObservationTextureDecoderTrainer.compute_batch(
        model, {**gpu_batch, "latent": latent, "guide_subs": guides, "original_output": original}, loss_weights
    )
    model.zero_grad(set_to_none=True)
    terms["loss"].backward()
    finite = all(bool(torch.isfinite(value).all()) for value in terms.values())
    gradient_audit = audit_gradient_ownership(model)
    injector_gradients = gradient_audit["injector_parameters_with_finite_gradients"]
    unsupported_max = float(diagnostics["unsupported_max_rgb_change"].detach().cpu())
    pbr_drift = float(diagnostics["max_pbr_drift"].detach().cpu())
    gates = {
        "cached_original_matches_no_injector": cached_baseline_max_abs <= 2e-3,
        "zero_init_matches_no_injector": zero_init_max_abs <= 2e-3,
        "unsupported_rgb_preserved": unsupported_max == 0.0,
        "initial_pbr_preserved": pbr_drift <= 2e-3,
        "decoder_frozen": audit["decoder_trainable_parameter_count"] == 0,
        "injector_has_finite_gradients": injector_gradients > 0,
        "loss_finite": finite,
        "gradient_ownership": gradient_audit["gradient_ownership"],
        "gradient_finite": gradient_audit["gradient_finite"],
    }
    report = {
        "part_name": args.part_name,
        "cached_original_max_abs": cached_baseline_max_abs,
        "zero_init_max_abs": zero_init_max_abs,
        "baseline_max_abs_error": cached_baseline_max_abs,
        "zero_init_max_abs_error": zero_init_max_abs,
        "unsupported_max_rgb_change": unsupported_max,
        "max_initial_pbr_drift": pbr_drift,
        "injector_parameters_with_finite_gradients": injector_gradients,
        "losses": {key: float(value.detach().cpu()) for key, value in terms.items()},
        "diagnostics": {key: float(value.detach().cpu()) for key, value in diagnostics.items()},
        "trainable_parameter_count": audit["trainable_parameter_count"],
        "decoder_trainable_parameters": gradient_audit["decoder_trainable_parameters"],
        "decoder_trainable_parameter_count": gradient_audit["decoder_trainable_parameters"],
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = Path(args.output)
    try:
        report = run_validation(args)
    except Exception as exc:  # Keep the smoke artifact useful for CI diagnosis.
        report = {"all_gates_pass": False, "error": f"{type(exc).__name__}: {exc}"}
        _atomic_json(output, report)
        print(report["error"], file=sys.stderr)
        return 1
    _atomic_json(output, report)
    return 0 if report["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
