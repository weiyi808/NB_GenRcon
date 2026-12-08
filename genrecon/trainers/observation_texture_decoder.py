"""Training support for frozen GenRecon texture decoder observation adapters."""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..models.observation_texture_decoder import DecoderInjectionOutput
from ..modules import sparse as sp
from ..observation_texture.decoder_cache import (
    DecoderObservationRecord,
    ObservationPyramidCache,
)
from ..observation_texture.decoder_losses import compute_decoder_observation_losses
from ..utils.mesh_utils import write_ply
from .basic import BasicTrainer
from .utils import master_params_to_model_params, model_grads_to_master_grads


class ObservationTextureDecoderTrainer(BasicTrainer):
    """Train only the observation encoder and gated decoder adapters."""

    def __init__(self, *args, loss_weights: dict[str, float], **kwargs) -> None:
        self.loss_weights = dict(loss_weights)
        self._validate_loss_weights(self.loss_weights)
        self.validate_batching(
            batch_size=kwargs.get("batch_size"),
            batch_size_per_gpu=kwargs.get("batch_size_per_gpu"),
            batch_split=kwargs.get("batch_split", 1),
        )
        super().__init__(*args, **kwargs)

    @staticmethod
    def validate_batching(
        *, batch_size: int | None = None,
        batch_size_per_gpu: int | None = None,
        batch_split: int = 1,
    ) -> None:
        if batch_size not in (None, 1) or batch_size_per_gpu not in (None, 1):
            raise ValueError("ObservationTextureDecoderTrainer requires batch size 1")
        if batch_split != 1:
            raise ValueError("ObservationTextureDecoderTrainer requires batch split 1")

    @staticmethod
    def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
        return getattr(model, "module", model)

    @classmethod
    def _model_parts(cls, model: torch.nn.Module) -> tuple[torch.nn.Module, torch.nn.Module]:
        model = cls._unwrap(model)
        decoder = getattr(model, "decoder", None)
        injector = getattr(model, "injector", None)
        if decoder is None or injector is None:
            raise ValueError("model must expose decoder and injector modules")
        return decoder, injector

    @classmethod
    def audit_parameter_partition(cls, model: torch.nn.Module) -> dict[str, int]:
        decoder, injector = cls._model_parts(model)
        decoder_trainable = sum(
            parameter.numel() for parameter in decoder.parameters() if parameter.requires_grad
        )
        if decoder_trainable:
            raise ValueError("decoder parameters must be frozen")
        injector_trainable = sum(
            parameter.numel() for parameter in injector.parameters() if parameter.requires_grad
        )
        if injector_trainable == 0:
            raise ValueError("injector must have at least one trainable parameter")
        injector_ids = {id(parameter) for parameter in injector.parameters()}
        unexpected = [
            name
            for name, parameter in cls._unwrap(model).named_parameters()
            if parameter.requires_grad and id(parameter) not in injector_ids
        ]
        if unexpected:
            raise ValueError(f"only injector parameters may be trainable: {unexpected}")
        total_trainable = sum(
            parameter.numel()
            for parameter in cls._unwrap(model).parameters()
            if parameter.requires_grad
        )
        return {
            "trainable_parameter_count": int(total_trainable),
            "injector_trainable_parameter_count": int(injector_trainable),
            "decoder_trainable_parameter_count": int(decoder_trainable),
        }

    def init_optimizer_and_more(self):
        self.audit_parameter_partition(next(iter(self.models.values())))
        super().init_optimizer_and_more()

    @staticmethod
    def _validate_loss_weights(weights: dict[str, float]) -> None:
        expected = {
            "rgb_weight",
            "gradient_weight",
            "outside_support_weight",
            "residual_weight",
            "gate_weight",
            "pbr_weight",
        }
        if set(weights) != expected:
            raise ValueError(f"loss_weights must contain exactly {sorted(expected)}")
        if any(not isinstance(value, (int, float)) or not np.isfinite(value) for value in weights.values()):
            raise ValueError("loss_weights must contain finite numbers")
        if any(float(value) < 0.0 for value in weights.values()):
            raise ValueError("loss_weights must be non-negative")

    @staticmethod
    def _pyramid_from_batch(batch: dict[str, Any]) -> ObservationPyramidCache:
        final = DecoderObservationRecord(
            coords=batch["stage_coords"]["64"].detach(),
            generated_rgb=batch["generated_rgb"].detach(),
            observed_rgb=batch["observed_rgb"].detach(),
            reliability=batch["reliability"].detach(),
            observation_mask=batch["observation_mask"].detach(),
            target_rgb=batch["target_rgb"].detach(),
            target_mask=batch["target_mask"].detach(),
            edges=batch["edges"].detach(),
            camera_ids=batch["camera_ids"].detach(),
        )
        return ObservationPyramidCache(
            final=final,
            stage_coords={
                stage: batch["stage_coords"][stage].detach()
                for stage in ("256", "128", "64")
            },
            parent_indices={
                name: batch["parent_indices"][name].detach()
                for name in ("64_to_128", "128_to_256")
            },
        )

    @staticmethod
    def _move_batch_to_device(value: Any, device: torch.device) -> Any:
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, sp.SparseTensor):
            return value.to(device)
        if isinstance(value, dict):
            return {key: ObservationTextureDecoderTrainer._move_batch_to_device(item, device) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(ObservationTextureDecoderTrainer._move_batch_to_device(item, device) for item in value)
        if isinstance(value, list):
            return [ObservationTextureDecoderTrainer._move_batch_to_device(item, device) for item in value]
        return value

    @staticmethod
    def compute_batch(
        model: torch.nn.Module,
        batch: dict[str, Any],
        loss_weights: dict[str, float],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        pyramid = ObservationTextureDecoderTrainer._pyramid_from_batch(batch)
        result = model(
            batch["latent"],
            batch["guide_subs"],
            pyramid,
            batch["original_output"],
            topology_token=batch.get("topology_token"),
        )
        if not isinstance(result, DecoderInjectionOutput):
            raise TypeError("observation decoder must return DecoderInjectionOutput")
        observation_support = result.support.get("64")
        if observation_support is None:
            observation_support = batch["observation_mask"].any(dim=1)
        terms = compute_decoder_observation_losses(
            prediction=result.output.feats,
            original=batch["original_output"].feats,
            target_rgb=batch["target_rgb"],
            target_mask=batch["target_mask"],
            observation_support=observation_support,
            owned_output_mask=batch["owned_output_mask"],
            edges=batch["edges"],
            residuals=result.residuals,
            gates=result.gates,
            stage_supports=result.support,
            weights=loss_weights,
        )
        if not bool(torch.isfinite(terms["loss"])):
            raise FloatingPointError("non-finite decoder observation loss")
        status = ObservationTextureDecoderTrainer._diagnostics(
            prediction=result.output.feats,
            original=batch["original_output"].feats,
            target_mask=batch["target_mask"],
            owned_output_mask=batch["owned_output_mask"],
            observation_support=observation_support,
            residuals=result.residuals,
            gates=result.gates,
            stage_supports=result.support,
        )
        ObservationTextureDecoderTrainer.audit_finite_values(terms, status)
        return terms, status

    def training_losses(self, **mb_data):
        model = self.training_models.get("model", next(iter(self.training_models.values())))
        return self.compute_batch(model, mb_data, self.loss_weights)

    @torch.no_grad()
    def validation_losses(self, **mb_data):
        model = self.training_models.get("model", next(iter(self.training_models.values())))
        return self.compute_batch(model, mb_data, self.loss_weights)

    @classmethod
    def audit_gradients(cls, model: torch.nn.Module) -> None:
        decoder, injector = cls._model_parts(model)
        injector_ids = {id(parameter) for parameter in injector.parameters()}
        for name, parameter in cls._unwrap(model).named_parameters():
            if id(parameter) not in injector_ids and parameter.grad is not None:
                raise FloatingPointError(f"non-injector received gradient: {name}")
        for name, parameter in decoder.named_parameters():
            if parameter.grad is not None:
                raise FloatingPointError(f"frozen decoder received gradient: {name}")
        trainable = [parameter for parameter in injector.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError("injector has no trainable parameters")
        for parameter in trainable:
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
                raise FloatingPointError("non-finite injector gradient")

    @staticmethod
    def audit_finite_values(*values: Any) -> bool:
        def visit(value: Any, label: str) -> None:
            if isinstance(value, dict):
                for key, item in value.items():
                    visit(item, f"{label}.{key}")
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    visit(item, f"{label}[{index}]")
            elif isinstance(value, torch.Tensor):
                if not bool(torch.isfinite(value).all()):
                    raise FloatingPointError(f"{label} is non-finite")
            elif isinstance(value, (int, float, np.number)):
                if not bool(np.isfinite(value)):
                    raise FloatingPointError(f"{label} is non-finite")

        for index, value in enumerate(values):
            visit(value, f"values[{index}]")
        return True

    @classmethod
    def audit_parameters(cls, model: torch.nn.Module) -> bool:
        for name, parameter in cls._unwrap(model).named_parameters():
            if not bool(torch.isfinite(parameter).all()):
                raise FloatingPointError(f"parameter {name} is non-finite")
        return True

    def run_step(self, data_list):
        """BasicTrainer's step with fail-fast loss and gradient audits."""
        self.audit_parameters(next(iter(self.models.values())))
        self.optimizer.zero_grad(set_to_none=True)
        for parameter in self.model_params:
            parameter.grad = None
        losses = []
        statuses = []
        amp_context = (
            partial(torch.autocast, device_type="cuda", dtype=self.mix_precision_dtype)
            if self.mix_precision_mode == "amp"
            else nullcontext
        )
        for mb_data in data_list:
            with amp_context():
                loss, status = self.training_losses(**mb_data)
                value = loss["loss"] / len(data_list)
            self.audit_finite_values(loss, status)
            if not bool(torch.isfinite(value)):
                raise FloatingPointError("non-finite decoder observation loss")
            if self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16:
                self.scaler.scale(value).backward()
            elif self.mix_precision_mode == "inflat_all" and self.mix_precision_dtype == torch.float16:
                (value * (2**self.log_scale)).backward()
            else:
                value.backward()
            self.audit_gradients(next(iter(self.models.values())))
            losses.append({key: item.item() if isinstance(item, torch.Tensor) else item for key, item in loss.items()})
            statuses.append({key: item.item() if isinstance(item, torch.Tensor) else item for key, item in status.items()})
        if self.grad_clip is not None:
            if self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16:
                self.scaler.unscale_(self.optimizer)
            elif self.mix_precision_mode == "inflat_all":
                model_grads_to_master_grads(self.model_params, self.master_params)
                if self.mix_precision_dtype == torch.float16:
                    for parameter in self.master_params:
                        if parameter.grad is not None:
                            parameter.grad.mul_(1.0 / (2**self.log_scale))
            if isinstance(self.grad_clip, float):
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.master_params, self.grad_clip
                )
            else:
                grad_norm = self.grad_clip(self.master_params)
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError("non-finite gradient norm")
            statuses[-1]["grad_norm"] = float(grad_norm)
        self.audit_parameters(next(iter(self.models.values())))
        if self.mix_precision_mode == "amp" and self.mix_precision_dtype == torch.float16:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif self.mix_precision_mode == "inflat_all":
            if self.grad_clip is None:
                model_grads_to_master_grads(self.model_params, self.master_params)
                if self.mix_precision_dtype == torch.float16:
                    for parameter in self.master_params:
                        if parameter.grad is not None:
                            parameter.grad.mul_(1.0 / (2**self.log_scale))
            if not all(
                parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                for parameter in self.master_params
            ):
                raise FloatingPointError("non-finite master gradient")
            self.optimizer.step()
            master_params_to_model_params(self.model_params, self.master_params)
        else:
            self.optimizer.step()
        self.audit_parameters(next(iter(self.models.values())))
        if self.lr_scheduler_config is not None:
            self.lr_scheduler.step()
        return {
            "loss": {key: float(np.mean([item[key] for item in losses])) for key in losses[0]},
            "status": {key: float(np.mean([item[key] for item in statuses])) for key in statuses[0]},
        }

    @staticmethod
    def _diagnostics(
        *, prediction, original, target_mask, owned_output_mask,
        observation_support, residuals, gates, stage_supports,
    ) -> dict[str, torch.Tensor]:
        owned_target = owned_output_mask & target_mask
        owned_non_target = owned_output_mask & ~target_mask
        zero = prediction.reshape(-1)[:1].float().sum() * 0.0
        gate = gates.get("64")
        final_support = stage_supports.get("64", observation_support)
        if gate is not None:
            gate = gate.reshape(-1)
            gate_target = gate[owned_target] if gate.shape[0] == owned_output_mask.shape[0] else gate[final_support]
            gate_other = gate[owned_non_target] if gate.shape[0] == owned_output_mask.shape[0] else gate[final_support]
            target_gate = gate_target.float().mean() if gate_target.numel() else zero
            other_gate = gate_other.float().mean() if gate_other.numel() else zero
        else:
            target_gate = zero
            other_gate = zero
        unsupported = owned_output_mask & ~observation_support
        pbr = owned_output_mask
        stage_residuals = {
            f"stage_residual_mean_{stage}": value.float().abs().mean()
            for stage, value in residuals.items()
        }
        if gate is not None and gate.numel():
            gate_values = gate.detach().float().reshape(-1)
            if gate_values.shape[0] == final_support.shape[0]:
                gate_values = gate_values[final_support]
            if not gate_values.numel():
                gate_values = prediction.reshape(-1)[:1].detach().float() * 0
            quantiles = torch.quantile(
                gate_values,
                torch.tensor([0.1, 0.5, 0.9], device=gate_values.device),
            )
        else:
            quantiles = torch.zeros(3, device=prediction.device, dtype=prediction.dtype)
        return {
            "target_gate_mean": target_gate,
            "non_target_gate_mean": other_gate,
            "target_gate_gap": target_gate - other_gate,
            "unsupported_max_rgb_change": (
                (prediction[unsupported, :3] - original[unsupported, :3]).float().abs().max()
                if bool(unsupported.any()) else zero
            ),
            "max_pbr_drift": (
                (prediction[pbr, 3:6] - original[pbr, 3:6]).float().abs().max()
                if bool(pbr.any()) else zero
            ),
            "gate_p10": quantiles[0],
            "gate_p50": quantiles[1],
            "gate_p90": quantiles[2],
            **stage_residuals,
        }

    @staticmethod
    def atomic_json(path: str | os.PathLike[str], value: dict[str, Any]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def atomic_ply(
        path: str | os.PathLike[str], vertices: np.ndarray, colors: np.ndarray
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            write_ply(
                str(temporary),
                vertices,
                np.empty((0, 3), dtype=np.int32),
                np.empty((0, 4), dtype=np.int32),
                vertex_colors=colors,
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def publish_snapshot_artifacts(
        directory: str | os.PathLike[str],
        ply_artifacts: dict[str, tuple[np.ndarray, np.ndarray]],
        report: dict[str, Any],
    ) -> None:
        """Publish three PLYs and the completion report as one filesystem transaction."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        ply_names = ("original", "predicted", "target")
        if set(ply_artifacts) != set(ply_names):
            raise ValueError("snapshot must contain original, predicted, and target PLYs")

        formal = {name: directory / f"{name}.ply" for name in ply_names}
        formal["report"] = directory / "report.json"
        temporary: dict[str, Path] = {}
        backups: dict[str, Path] = {}
        published: list[str] = []
        preserved_backups: set[str] = set()
        try:
            # Complete all writes before touching an existing formal artifact.
            for name in ply_names:
                temporary[name] = directory / f".{formal[name].name}.{uuid.uuid4().hex}.tmp"
                vertices, colors = ply_artifacts[name]
                write_ply(
                    str(temporary[name]),
                    vertices,
                    np.empty((0, 3), dtype=np.int32),
                    np.empty((0, 4), dtype=np.int32),
                    vertex_colors=colors,
                )
                if not temporary[name].is_file() or temporary[name].stat().st_size == 0:
                    raise IOError(f"temporary PLY was not written: {name}")

            temporary["report"] = directory / f".{formal['report'].name}.{uuid.uuid4().hex}.tmp"
            report_value = dict(report)
            report_value["complete"] = True
            with temporary["report"].open("w", encoding="utf-8") as stream:
                json.dump(report_value, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
            if not temporary["report"].is_file() or temporary["report"].stat().st_size == 0:
                raise IOError("temporary snapshot report was not written")
            if json.loads(temporary["report"].read_text(encoding="utf-8")).get("complete") is not True:
                raise IOError("temporary snapshot report is not complete")

            # Back up every existing formal artifact before publishing any new one.
            for name in (*ply_names, "report"):
                if formal[name].exists():
                    backups[name] = directory / f".{formal[name].name}.{uuid.uuid4().hex}.bak"
                    os.replace(formal[name], backups[name])

            for name in ply_names:
                os.replace(temporary[name], formal[name])
                published.append(name)
            os.replace(temporary["report"], formal["report"])
            published.append("report")
        except BaseException as publication_error:
            # Remove new files, then restore old files. A failed restore leaves its
            # backup available for manual recovery instead of deleting the only copy.
            rollback_errors: list[BaseException] = []
            try:
                for name in reversed(published):
                    formal[name].unlink(missing_ok=True)
                for name in (*ply_names, "report"):
                    backup = backups.get(name)
                    if backup is None or not backup.exists():
                        continue
                    try:
                        formal[name].unlink(missing_ok=True)
                        os.replace(backup, formal[name])
                    except BaseException as restore_error:
                        rollback_errors.append(restore_error)
                        preserved_backups.update(
                            candidate
                            for candidate, candidate_path in backups.items()
                            if candidate_path.exists()
                        )
                        break
            except BaseException as cleanup_error:
                rollback_errors.append(cleanup_error)
                preserved_backups.update(
                    candidate
                    for candidate, candidate_path in backups.items()
                    if candidate_path.exists()
                )
            if rollback_errors:
                formal["report"].unlink(missing_ok=True)
                details = "; ".join(str(error) for error in rollback_errors)
                raise RuntimeError(
                    f"snapshot publication failed: {publication_error}; "
                    f"snapshot rollback failed: {details}"
                ) from publication_error
            raise
        finally:
            for path in temporary.values():
                path.unlink(missing_ok=True)
            for name, path in backups.items():
                if name not in preserved_backups:
                    path.unlink(missing_ok=True)

    @staticmethod
    def target_base_color(
        original_rgb: torch.Tensor, target_rgb: torch.Tensor, target_mask: torch.Tensor
    ) -> torch.Tensor:
        if original_rgb.shape != target_rgb.shape or original_rgb.ndim != 2 or original_rgb.shape[1] != 3:
            raise ValueError("original_rgb and target_rgb must both have shape (P, 3)")
        if target_mask.dtype is not torch.bool or target_mask.shape != (original_rgb.shape[0],):
            raise ValueError("target_mask must be bool with shape (P,)")
        return torch.where(target_mask[:, None], target_rgb, original_rgb)

    @staticmethod
    def _color(value: torch.Tensor) -> np.ndarray:
        return torch.clamp(value.detach().float(), 0.0, 1.0).mul(255).round().to(torch.uint8).cpu().numpy()

    @torch.no_grad()
    def snapshot(self, suffix=None, num_samples=1, batch_size=1, verbose=False):
        del num_samples, batch_size, verbose
        if not getattr(self, "is_master", True):
            return
        sample = self.dataset[0]
        model = self.models.get("model", next(iter(self.models.values())))
        device = next(model.parameters()).device
        self.audit_parameters(model)
        batch = self._move_batch_to_device(sample, device)
        terms, status = self.compute_batch(model, batch, self.loss_weights)
        pyramid = self._pyramid_from_batch(batch)
        result = model(batch["latent"], batch["guide_subs"], pyramid, batch["original_output"], topology_token=batch.get("topology_token"))
        self.audit_parameters(model)
        self.audit_finite_values(terms, status)
        owned = batch["owned_output_mask"]
        directory = Path(self.output_dir) / "samples" / (suffix or f"step{self.step:07d}")
        directory.mkdir(parents=True, exist_ok=True)
        vertices = batch["original_output"].coords[:, 1:4].float().cpu().numpy()[owned.cpu().numpy()]
        target = batch["target_rgb"]
        target = self.target_base_color(
            batch["original_output"].feats[:, :3], target, batch["target_mask"]
        )
        colors = {
            "original": batch["original_output"].feats[:, :3],
            "predicted": result.output.feats[:, :3],
            "target": target,
        }
        report = {
            "losses": {key: float(value.detach().cpu()) for key, value in terms.items()},
            "diagnostics": {key: float(value.detach().cpu()) for key, value in status.items()},
            "gate_percentiles": {
                "p10": float(status["gate_p10"].detach().cpu()),
                "p50": float(status["gate_p50"].detach().cpu()),
                "p90": float(status["gate_p90"].detach().cpu()),
            },
            "target_gate_gap": float(status["target_gate_gap"].detach().cpu()),
            "unsupported_max_rgb_change": float(status["unsupported_max_rgb_change"].detach().cpu()),
            "max_pbr_drift": float(status["max_pbr_drift"].detach().cpu()),
            "stage_residual_means": {
                key.removeprefix("stage_residual_mean_"): float(value.detach().cpu())
                for key, value in status.items()
                if key.startswith("stage_residual_mean_")
            },
            "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            "checkpoint_fingerprints": {
                key: sample[key] for key in sample if key.endswith("_sha256")
            },
        }
        self.publish_snapshot_artifacts(
            directory,
            {
                name: (vertices, self._color(color[owned]))
                for name, color in colors.items()
            },
            report,
        )

    def profile(self, wait=2, warmup=3, active=5, steps=None):
        if self.step != 0:
            raise ValueError("profile requires a fresh output directory without checkpoints")
        profiled_steps = wait + warmup + active
        total_steps = profiled_steps if steps is None and self.max_steps < profiled_steps else (self.max_steps if steps is None else steps)
        if total_steps < profiled_steps:
            raise ValueError("profile steps must cover the requested profiler schedule")
        trace_dir = Path(self.output_dir) / "profile"
        trace_dir.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        first_loss = last_loss = None
        values_finite = True
        parameters_finite = True
        gradients_finite = True
        with torch.profiler.profile(
            schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(trace_dir)),
            profile_memory=True,
            with_stack=True,
        ) as profiler:
            for _ in range(total_steps):
                log = self.run_step(self.load_data())
                first_loss = log["loss"]["loss"] if first_loss is None else first_loss
                last_loss = log["loss"]["loss"]
                values_finite &= self._nested_values_are_finite(log)
                model = next(iter(self.models.values())) if hasattr(self, "models") else None
                if model is not None:
                    parameters_finite &= self._parameters_are_finite(model)
                    gradients_finite &= self._gradients_are_finite(model)
                if not all((values_finite, parameters_finite, gradients_finite)):
                    raise FloatingPointError("profile detected non-finite values")
                self.step += 1
                profiler.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        summary = {
            "steps": total_steps,
            "profiled_steps": profiled_steps,
            "elapsed_seconds": elapsed,
            "seconds_per_step": elapsed / total_steps,
            "peak_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2,
            "peak_reserved_mb": torch.cuda.max_memory_reserved() / 1024**2,
            "first_loss": first_loss,
            "last_loss": last_loss,
            "values_finite": values_finite,
            "parameters_finite": parameters_finite,
            "gradients_finite": gradients_finite,
        }
        self.atomic_json(Path(self.output_dir) / "profile_summary.json", summary)

    @staticmethod
    def _nested_values_are_finite(value: Any) -> bool:
        if isinstance(value, dict):
            return all(ObservationTextureDecoderTrainer._nested_values_are_finite(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return all(ObservationTextureDecoderTrainer._nested_values_are_finite(item) for item in value)
        if isinstance(value, torch.Tensor):
            return bool(torch.isfinite(value).all())
        if isinstance(value, (int, float, np.number)):
            return bool(np.isfinite(value))
        return True

    @staticmethod
    def _parameters_are_finite(model: torch.nn.Module) -> bool:
        return all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters())

    @staticmethod
    def _gradients_are_finite(model: torch.nn.Module) -> bool:
        return all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        )


__all__ = ["ObservationTextureDecoderTrainer"]
