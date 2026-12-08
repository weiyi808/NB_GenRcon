import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import torch

from genrecon.models.observation_texture import ObservationTextureRefiner
from genrecon.trainers.observation_texture import (
    ObservationTextureRefinementTrainer,
)


class ObservationTextureTrainerTests(unittest.TestCase):
    def test_refinement_diagnostics_measure_gate_gap_and_preservation(self) -> None:
        diagnostics = ObservationTextureRefinementTrainer._refinement_diagnostics(
            final_rgb=torch.tensor([[0.5, 0.5, 0.5], [0.2, 0.2, 0.2]]),
            generated_rgb=torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.2, 0.2]]),
            replacement_gate=torch.tensor([[0.75], [0.0]]),
            target_support=torch.tensor([True, False]),
            observation_support=torch.tensor([True, False]),
        )
        self.assertEqual(diagnostics["target_supported_gate_mean"], 0.75)
        self.assertEqual(diagnostics["target_unsupported_gate_mean"], 0.0)
        self.assertEqual(diagnostics["target_gate_gap"], 0.75)
        self.assertEqual(diagnostics["unsupported_max_rgb_change"], 0.0)

    def test_dataset_image_snapshot_is_disabled_for_sparse_point_cache(self) -> None:
        trainer = object.__new__(ObservationTextureRefinementTrainer)
        self.assertIsNone(trainer.snapshot_dataset())

    def test_compute_batch_backpropagates_finite_gradients(self) -> None:
        model = ObservationTextureRefiner(
            hidden_channels=16, reliability_channels=4
        )
        batch = {
            "generated_rgb": torch.full((4, 3), 0.25),
            "observed_rgb": torch.full((4, 2, 3), 0.75),
            "reliability": torch.ones(4, 2, 4),
            "observation_mask": torch.ones(4, 2, dtype=torch.bool),
            "target_rgb": torch.full((4, 3), 0.75),
            "target_mask": torch.ones(4, dtype=torch.bool),
            "edges": torch.tensor([[0, 1], [1, 2], [2, 3]]),
        }
        terms, status = ObservationTextureRefinementTrainer.compute_batch(
            model,
            batch,
            {
                "rgb_weight": 1.0,
                "gradient_weight": 0.5,
                "gate_weight": 0.05,
                "preserve_weight": 2.0,
            },
        )
        self.assertEqual(
            set(terms), {"loss", "rgb", "gradient", "gate", "preserve"}
        )
        self.assertEqual(set(status), {"gate_mean", "confidence_mean"})
        terms["loss"].backward()
        for parameter in (
            model.view_score.weight,
            model.delta_head.weight,
            model.gate_head.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_profile_runs_max_steps_and_writes_summary(self) -> None:
        trainer = object.__new__(ObservationTextureRefinementTrainer)
        trainer.max_steps = 2
        trainer.step = 0
        trainer.load_data = MagicMock(side_effect=[["first"], ["second"]])
        trainer.run_step = MagicMock(
            side_effect=[
                {"loss": {"loss": 1.0}, "vram": {"peak_mb": 10.0}},
                {"loss": {"loss": 0.5}, "vram": {"peak_mb": 12.0}},
            ]
        )
        profiler = MagicMock()
        profiler.__enter__.return_value = profiler
        profiler.__exit__.return_value = False
        with tempfile.TemporaryDirectory() as root:
            trainer.output_dir = root
            with (
                patch("torch.profiler.schedule", return_value=object()),
                patch(
                    "torch.profiler.tensorboard_trace_handler",
                    return_value=MagicMock(),
                ),
                patch("torch.profiler.profile", return_value=profiler),
                patch("torch.cuda.synchronize"),
                patch("torch.cuda.reset_peak_memory_stats"),
                patch("torch.cuda.max_memory_allocated", return_value=10 * 1024**2),
                patch("torch.cuda.max_memory_reserved", return_value=12 * 1024**2),
                patch("time.perf_counter", side_effect=[10.0, 12.0]),
            ):
                trainer.profile(wait=0, warmup=0, active=1)
            summary = json.loads(
                (Path(root) / "profile_summary.json").read_text()
            )

        self.assertEqual(trainer.run_step.call_args_list, [call(["first"]), call(["second"])])
        self.assertEqual(summary["steps"], 2)
        self.assertEqual(summary["seconds_per_step"], 1.0)
        self.assertEqual(summary["peak_reserved_mb"], 12.0)
        self.assertEqual(summary["first_loss"], 1.0)
        self.assertEqual(summary["last_loss"], 0.5)

    def test_profile_rejects_resume_to_avoid_extra_training_steps(self) -> None:
        trainer = object.__new__(ObservationTextureRefinementTrainer)
        trainer.step = 10
        trainer.max_steps = 200
        with self.assertRaisesRegex(ValueError, "fresh output directory"):
            trainer.profile()


if __name__ == "__main__":
    unittest.main()
