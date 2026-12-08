"""Trainer for cached, frozen-decoder observation texture refinement."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..observation_texture.losses import compute_observation_texture_losses
from ..utils.data_utils import ResumableSampler, cycle, recursive_to_device
from ..utils.mesh_utils import write_ply
from .basic import BasicTrainer


class ObservationTextureRefinementTrainer(BasicTrainer):
    def __init__(self, *args, loss_weights: dict[str, float], **kwargs) -> None:
        batch_size_per_gpu = kwargs.get("batch_size_per_gpu")
        batch_size = kwargs.get("batch_size")
        if batch_size_per_gpu not in (None, 1) or batch_size not in (None, 1):
            raise ValueError(
                "ObservationTextureRefinementTrainer requires micro-batch 1"
            )
        required = {
            "rgb_weight",
            "gradient_weight",
            "gate_weight",
            "preserve_weight",
        }
        if set(loss_weights) != required:
            raise ValueError(f"loss_weights must contain exactly {sorted(required)}")
        self.loss_weights = {
            name: float(value) for name, value in loss_weights.items()
        }
        super().__init__(*args, **kwargs)

    def prepare_dataloader(self, **kwargs) -> None:
        if self.batch_size_per_gpu != 1 or self.batch_split != 1:
            raise ValueError(
                "ObservationTextureRefinementTrainer requires micro-batch 1"
            )
        self.data_sampler = ResumableSampler(self.dataset, shuffle=True)
        persistent = self.num_workers_per_gpu > 0
        self.dataloader = DataLoader(
            self.dataset,
            batch_size=1,
            num_workers=self.num_workers_per_gpu,
            pin_memory=True,
            drop_last=True,
            persistent_workers=persistent,
            collate_fn=self.dataset.collate_fn,
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)
        if self.val_dataset is None:
            self.val_dataloader = None
        else:
            self.val_data_sampler = ResumableSampler(
                self.val_dataset, shuffle=False
            )
            self.val_dataloader = DataLoader(
                self.val_dataset,
                batch_size=1,
                num_workers=self.num_workers_per_gpu,
                pin_memory=True,
                drop_last=False,
                persistent_workers=persistent,
                collate_fn=self.val_dataset.collate_fn,
                sampler=self.val_data_sampler,
            )

    @staticmethod
    def compute_batch(
        model: torch.nn.Module,
        batch: dict[str, Any],
        loss_weights: dict[str, float],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        output = model(
            batch["generated_rgb"],
            batch["observed_rgb"],
            batch["reliability"],
            batch["observation_mask"],
        )
        terms = compute_observation_texture_losses(
            output,
            batch["target_rgb"],
            batch["target_mask"],
            batch["edges"],
            batch["generated_rgb"],
            **loss_weights,
        )
        status = {
            "gate_mean": output.replacement_gate.mean(),
            "confidence_mean": output.confidence.mean(),
        }
        return terms, status

    def training_losses(self, **batch):
        return self.compute_batch(
            self.training_models["refiner"], batch, self.loss_weights
        )

    @torch.no_grad()
    def validation_losses(self, **batch):
        return self.compute_batch(
            self.training_models["refiner"], batch, self.loss_weights
        )

    @staticmethod
    def _atomic_json(path: Path, value: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(value, stream, indent=2)
                stream.write("\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @torch.no_grad()
    def snapshot(
        self,
        suffix: str | None = None,
        num_samples: int = 1,
        batch_size: int = 1,
        verbose: bool = False,
    ) -> None:
        del num_samples, batch_size, verbose
        if suffix is None:
            suffix = f"step{self.step:07d}"
        sample = recursive_to_device(self.dataset[0], self.device)
        model = self.models["refiner"]
        was_training = model.training
        model.eval()
        output = model(
            sample["generated_rgb"],
            sample["observed_rgb"],
            sample["reliability"],
            sample["observation_mask"],
        )
        terms = compute_observation_texture_losses(
            output,
            sample["target_rgb"],
            sample["target_mask"],
            sample["edges"],
            sample["generated_rgb"],
            **self.loss_weights,
        )
        if was_training:
            model.train()
        if not self.is_master:
            return

        output_dir = Path(self.output_dir) / "samples" / suffix
        output_dir.mkdir(parents=True, exist_ok=True)
        vertices = sample["coords"].detach().float().cpu().numpy()
        empty_tris = np.empty((0, 3), dtype=np.int32)
        empty_quads = np.empty((0, 4), dtype=np.int32)

        target = torch.where(
            sample["target_mask"][:, None],
            sample["target_rgb"],
            sample["generated_rgb"],
        )
        colors = {
            "generated": sample["generated_rgb"],
            "target": target,
            "final": output.final_rgb,
        }
        for name, color in colors.items():
            rgb = (
                torch.clamp(color, 0.0, 1.0)
                .mul(255.0)
                .round()
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            write_ply(
                str(output_dir / f"{name}.ply"),
                vertices,
                empty_tris,
                empty_quads,
                vertex_colors=rgb,
            )

        support = sample["observation_mask"].any(dim=1)
        supported_gate = output.replacement_gate[support].flatten()
        percentiles = [0.0, 0.0, 0.0]
        if supported_gate.numel():
            percentiles = [
                float(value)
                for value in torch.quantile(
                    supported_gate.float(),
                    torch.tensor(
                        [0.1, 0.5, 0.9], device=supported_gate.device
                    ),
                ).cpu()
            ]
        report = {
            "sample_id": sample["sample_id"],
            "point_count": int(sample["coords"].shape[0]),
            "observed_point_count": int(support.sum()),
            "target_point_count": int(sample["target_mask"].sum()),
            "gate_p10_p50_p90": percentiles,
            "losses": {name: float(value.detach().cpu()) for name, value in terms.items()},
        }
        report.update(
            self._refinement_diagnostics(
                final_rgb=output.final_rgb,
                generated_rgb=sample["generated_rgb"],
                replacement_gate=output.replacement_gate,
                target_support=sample["target_mask"],
                observation_support=support,
            )
        )
        self._atomic_json(output_dir / "report.json", report)

    @torch.no_grad()
    def run_snapshot(self, *args, **kwargs) -> dict:
        del args, kwargs
        return {}

    @torch.no_grad()
    def snapshot_dataset(self, *args, **kwargs) -> None:
        del args, kwargs
        return None

    @staticmethod
    def _refinement_diagnostics(
        *,
        final_rgb: torch.Tensor,
        generated_rgb: torch.Tensor,
        replacement_gate: torch.Tensor,
        target_support: torch.Tensor,
        observation_support: torch.Tensor,
    ) -> dict[str, float]:
        supported_gate = replacement_gate[target_support]
        unsupported_gate = replacement_gate[~target_support]
        supported_mean = (
            float(supported_gate.float().mean()) if supported_gate.numel() else 0.0
        )
        unsupported_mean = (
            float(unsupported_gate.float().mean())
            if unsupported_gate.numel()
            else 0.0
        )
        unsupported_change = torch.abs(
            final_rgb[~observation_support] - generated_rgb[~observation_support]
        )
        unsupported_max = (
            float(unsupported_change.float().max())
            if unsupported_change.numel()
            else 0.0
        )
        return {
            "target_supported_gate_mean": supported_mean,
            "target_unsupported_gate_mean": unsupported_mean,
            "target_gate_gap": supported_mean - unsupported_mean,
            "unsupported_max_rgb_change": unsupported_max,
        }

    def profile(self, wait: int = 2, warmup: int = 3, active: int = 5) -> None:
        """Profile the scheduled steps and continue through the smoke-run budget."""
        if self.step != 0:
            raise ValueError(
                "profile requires a fresh output directory without checkpoints"
            )
        schedule_steps = wait + warmup + active
        total_steps = max(int(self.max_steps), schedule_steps)
        trace_dir = Path(self.output_dir) / "profile"
        trace_dir.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        first_loss = None
        last_loss = None
        values_finite = True
        parameters_finite = True
        gradients_finite = True

        with torch.profiler.profile(
            schedule=torch.profiler.schedule(
                wait=wait, warmup=warmup, active=active, repeat=1
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                str(trace_dir)
            ),
            profile_memory=True,
            with_stack=True,
        ) as profiler:
            for _ in range(total_steps):
                step_log = self.run_step(self.load_data())
                loss = float(step_log["loss"]["loss"])
                first_loss = loss if first_loss is None else first_loss
                last_loss = loss
                values_finite &= self._nested_values_are_finite(step_log)
                parameters = getattr(self, "model_params", ())
                parameters_finite &= all(
                    bool(torch.isfinite(parameter).all())
                    for parameter in parameters
                )
                gradients_finite &= all(
                    parameter.grad is None
                    or bool(torch.isfinite(parameter.grad).all())
                    for parameter in parameters
                )
                self.step += 1
                profiler.step()

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        summary = {
            "steps": total_steps,
            "profiled_steps": schedule_steps,
            "elapsed_seconds": elapsed,
            "seconds_per_step": elapsed / total_steps,
            "projected_30000_step_hours": elapsed / total_steps * 30000 / 3600,
            "peak_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2,
            "peak_reserved_mb": torch.cuda.max_memory_reserved() / 1024**2,
            "first_loss": first_loss,
            "last_loss": last_loss,
            "values_finite": values_finite,
            "parameters_finite": parameters_finite,
            "gradients_finite": gradients_finite,
        }
        self._atomic_json(Path(self.output_dir) / "profile_summary.json", summary)
        if not all(
            (values_finite, parameters_finite, gradients_finite)
        ):
            raise FloatingPointError(
                "profile detected non-finite losses, parameters, or gradients"
            )

    @staticmethod
    def _nested_values_are_finite(value: Any) -> bool:
        if isinstance(value, dict):
            return all(
                ObservationTextureRefinementTrainer._nested_values_are_finite(item)
                for item in value.values()
            )
        if isinstance(value, (list, tuple)):
            return all(
                ObservationTextureRefinementTrainer._nested_values_are_finite(item)
                for item in value
            )
        if isinstance(value, torch.Tensor):
            return bool(torch.isfinite(value).all())
        if isinstance(value, (int, float, np.number)):
            return bool(np.isfinite(value))
        return True
