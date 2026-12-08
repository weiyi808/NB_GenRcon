import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import torch
import torch.nn as nn

from genrecon.models.observation_texture_decoder import DecoderInjectionOutput
from genrecon.models import ObservationInjectedTextureDecoder
from genrecon.tests.test_observation_texture_decoder_model import (
    FakeTextureDecoder,
    make_pyramid,
)
from genrecon.modules import sparse as sp
from genrecon.trainers.observation_texture_decoder import (
    ObservationTextureDecoderTrainer,
)
from nb_code.validate_observation_texture_decoder import (
    audit_gradient_ownership,
    build_parser,
    run_validation,
)


class FakeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))


class FakeInjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = FakeDecoder()
        self.injector = FakeInjector()


class GradientModel(FakeModel):
    pass


class ObservationTextureDecoderTrainerTests(unittest.TestCase):
    def test_batch_size_validation_requires_microbatch_one(self):
        with self.assertRaisesRegex(ValueError, "batch size"):
            ObservationTextureDecoderTrainer.validate_batching(batch_size=2, batch_split=1)
        with self.assertRaisesRegex(ValueError, "batch split"):
            ObservationTextureDecoderTrainer.validate_batching(batch_size=1, batch_split=2)

    def test_parameter_audit_rejects_trainable_decoder_and_missing_injector(self):
        model = FakeModel()
        model.decoder.weight.requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "decoder.*frozen"):
            ObservationTextureDecoderTrainer.audit_parameter_partition(model)
        model.decoder.weight.requires_grad_(False)
        model.injector.weight.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "injector"):
            ObservationTextureDecoderTrainer.audit_parameter_partition(model)

    def test_parameter_audit_accepts_frozen_decoder_and_trainable_injector(self):
        model = FakeModel()
        model.decoder.weight.requires_grad_(False)
        audit = ObservationTextureDecoderTrainer.audit_parameter_partition(model)
        self.assertEqual(audit["trainable_parameter_count"], 1)
        self.assertEqual(audit["decoder_trainable_parameter_count"], 0)

    def test_atomic_json_write_and_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "report.json"
            ObservationTextureDecoderTrainer.atomic_json(path, {"ok": True})
            self.assertEqual(json.loads(path.read_text())["ok"], True)
            with patch("os.replace", side_effect=OSError("replace failed")):
                with self.assertRaises(OSError):
                    ObservationTextureDecoderTrainer.atomic_json(path, {"ok": False})
            self.assertEqual(json.loads(path.read_text())["ok"], True)
            self.assertEqual(list(Path(root).glob("*.tmp")), [])

    def test_nonfinite_gradient_is_rejected_before_step(self):
        model = FakeModel()
        model.decoder.weight.requires_grad_(False)
        model.injector.weight.grad = torch.tensor(float("nan"))
        with self.assertRaisesRegex(FloatingPointError, "gradient"):
            ObservationTextureDecoderTrainer.audit_gradients(model)

    def test_each_loss_and_diagnostic_value_is_a_finite_gate(self):
        with self.assertRaisesRegex(FloatingPointError, "rgb"):
            ObservationTextureDecoderTrainer.audit_finite_values(
                {"loss": torch.tensor(1.0), "rgb": torch.tensor(float("nan"))},
                {"target_gate_gap": torch.tensor(0.0)},
            )
        with self.assertRaisesRegex(FloatingPointError, "target_gate_gap"):
            ObservationTextureDecoderTrainer.audit_finite_values(
                {"loss": torch.tensor(1.0), "rgb": torch.tensor(0.0)},
                {"target_gate_gap": torch.tensor(float("inf"))},
            )

    def test_parameter_finiteness_is_checked_for_decoder_and_injector(self):
        model = FakeModel()
        model.decoder.weight.requires_grad_(False)
        model.decoder.weight.data.fill_(float("nan"))
        with self.assertRaisesRegex(FloatingPointError, "parameter"):
            ObservationTextureDecoderTrainer.audit_parameters(model)

    def test_validator_gradient_audit_classifies_decoder_and_injector(self):
        model = GradientModel()
        model.decoder.weight.requires_grad_(False)
        model.injector.weight.grad = torch.tensor(1.0)
        result = audit_gradient_ownership(model)
        self.assertTrue(result["gradient_ownership"])
        self.assertTrue(result["gradient_finite"])
        self.assertEqual(result["decoder_trainable_parameters"], 0)
        self.assertGreater(result["injector_parameters_with_finite_gradients"], 0)

        model.decoder.weight.grad = torch.tensor(1.0)
        result = audit_gradient_ownership(model)
        self.assertFalse(result["gradient_ownership"])
        model.decoder.weight.grad = None
        model.injector.weight.grad = torch.tensor(float("nan"))
        result = audit_gradient_ownership(model)
        self.assertFalse(result["gradient_finite"])

    def test_atomic_ply_failure_keeps_formal_file_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "predicted.ply"
            path.write_bytes(b"old")
            with patch(
                "genrecon.trainers.observation_texture_decoder.write_ply",
                side_effect=OSError("write failed"),
            ):
                with self.assertRaises(OSError):
                    ObservationTextureDecoderTrainer.atomic_ply(
                        path,
                        torch.zeros(1, 3).numpy(),
                        torch.zeros(1, 3, dtype=torch.uint8).numpy(),
                    )
            self.assertEqual(path.read_bytes(), b"old")
            self.assertEqual(list(Path(root).glob("*.tmp")), [])

    def test_atomic_ply_rename_failure_keeps_formal_file_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "predicted.ply"
            path.write_bytes(b"old")
            with patch(
                "genrecon.trainers.observation_texture_decoder.os.replace",
                side_effect=OSError("rename failed"),
            ):
                with self.assertRaises(OSError):
                    ObservationTextureDecoderTrainer.atomic_ply(
                        path,
                        torch.zeros(1, 3).numpy(),
                        torch.zeros(1, 3, dtype=torch.uint8).numpy(),
                    )
            self.assertEqual(path.read_bytes(), b"old")
            self.assertEqual(list(Path(root).glob("*.tmp")), [])

    def test_target_color_falls_back_to_original_for_non_target_rows(self):
        original = torch.tensor([[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]])
        target = torch.tensor([[0.9, 0.8, 0.7], [0.0, 0.1, 0.2]])
        mask = torch.tensor([True, False])
        actual = ObservationTextureDecoderTrainer.target_base_color(
            original, target, mask
        )
        torch.testing.assert_close(actual, torch.tensor([[0.9, 0.8, 0.7], [0.7, 0.8, 0.9]]))

    def test_pyramid_from_batch_preserves_current_device_without_cpu_transfer(self):
        pyramid = make_pyramid()
        batch = {
            "stage_coords": pyramid.stage_coords,
            "parent_indices": pyramid.parent_indices,
            "generated_rgb": pyramid.final.generated_rgb,
            "observed_rgb": pyramid.final.observed_rgb,
            "reliability": pyramid.final.reliability,
            "observation_mask": pyramid.final.observation_mask,
            "target_rgb": pyramid.final.target_rgb,
            "target_mask": pyramid.final.target_mask,
            "edges": pyramid.final.edges,
            "camera_ids": pyramid.final.camera_ids,
        }
        with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected CPU transfer")):
            actual = ObservationTextureDecoderTrainer._pyramid_from_batch(batch)
        self.assertEqual(actual.final.coords.device, batch["stage_coords"]["64"].device)
        self.assertEqual(actual.parent_indices["64_to_128"].device, batch["parent_indices"]["64_to_128"].device)

    @staticmethod
    def _real_cpu_batch():
        decoder = FakeTextureDecoder()
        latent = sp.SparseTensor(
            torch.ones((2, 2)),
            torch.tensor([[0, 0, 0, 0], [0, 4, 0, 0]], dtype=torch.int32),
        )
        guides = tuple(latent.replace(torch.ones_like(latent.feats)) for _ in range(4))
        baseline = decoder(latent, guide_subs=guides)
        original = baseline.replace(baseline.feats * 0.5 + 0.5)
        pyramid = make_pyramid()
        return {
            "latent": latent,
            "guide_subs": guides,
            "original_output": original,
            "stage_coords": pyramid.stage_coords,
            "parent_indices": pyramid.parent_indices,
            "generated_rgb": pyramid.final.generated_rgb,
            "observed_rgb": pyramid.final.observed_rgb,
            "reliability": pyramid.final.reliability,
            "observation_mask": pyramid.final.observation_mask,
            "target_rgb": pyramid.final.target_rgb,
            "target_mask": pyramid.final.target_mask,
            "edges": pyramid.final.edges,
            "camera_ids": pyramid.final.camera_ids,
            "owned_output_mask": torch.ones(2, dtype=torch.bool),
        }

    @staticmethod
    def _real_cpu_trainer(model, batch, output_dir):
        trainer = object.__new__(ObservationTextureDecoderTrainer)
        trainer.models = {"model": model}
        trainer.training_models = trainer.models
        trainer.model_params = [p for p in model.parameters() if p.requires_grad]
        trainer.optimizer = torch.optim.SGD(trainer.model_params, lr=0.1)
        trainer.master_params = []
        trainer.grad_clip = 1.0
        trainer.mix_precision_mode = None
        trainer.mix_precision_dtype = torch.float32
        trainer.lr_scheduler_config = None
        trainer.loss_weights = {
            "rgb_weight": 1.0,
            "gradient_weight": 0.5,
            "outside_support_weight": 2.0,
            "residual_weight": 0.001,
            "gate_weight": 0.01,
            "pbr_weight": 10.0,
        }
        trainer.dataset = [batch]
        trainer.output_dir = output_dir
        trainer.step = 0
        trainer.is_master = True
        return trainer

    def test_real_cpu_run_step_updates_only_injector_and_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            batch = self._real_cpu_batch()
            model = ObservationInjectedTextureDecoder.from_decoder(FakeTextureDecoder(), [64])
            trainer = self._real_cpu_trainer(model, batch, root)
            decoder_before = [parameter.detach().clone() for parameter in model.decoder.parameters()]
            injector_before = [parameter.detach().clone() for parameter in model.injector.parameters()]
            log = trainer.run_step([batch])
            self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in log["loss"].values()))
            self.assertTrue(all(torch.equal(before, after) for before, after in zip(decoder_before, model.decoder.parameters())))
            self.assertTrue(any(not torch.equal(before, after) for before, after in zip(injector_before, model.injector.parameters())))
            trainer.snapshot(suffix="cpu")
            sample_dir = Path(root) / "samples" / "cpu"
            self.assertTrue(json.loads((sample_dir / "report.json").read_text())["complete"])
            self.assertEqual(
                {path.name for path in sample_dir.iterdir()},
                {"original.ply", "predicted.ply", "target.ply", "report.json"},
            )

    def test_real_validator_path_runs_with_real_wrapper_and_cpu_data(self):
        with tempfile.TemporaryDirectory() as root:
            batch = self._real_cpu_batch()
            config_path = Path(root) / "config.json"
            config_path.write_text(json.dumps({"trainer": {"loss_weights": {
                "rgb_weight": 1.0, "gradient_weight": 0.5,
                "outside_support_weight": 2.0, "residual_weight": 0.001,
                "gate_weight": 0.01, "pbr_weight": 10.0,
            }}}))
            args = build_parser().parse_args([
                "--config", str(config_path), "--cache-dir", root,
                "--part-name", "chunk_007", "--output", str(Path(root) / "smoke.json"),
                "--device", "cpu",
            ])

            class Dataset:
                _part_names = ["chunk_007"]

                def __len__(self):
                    return 1

                def __getitem__(self, index):
                    self.assert_index = index
                    return batch

            def model_factory(_config, device):
                return ObservationInjectedTextureDecoder.from_decoder(FakeTextureDecoder(), [64]).to(device)

            report = run_validation(
                args,
                dataset_factory=lambda _root: Dataset(),
                model_factory=model_factory,
            )
            self.assertTrue(report["all_gates_pass"])
            self.assertEqual(report["decoder_trainable_parameters"], 0)

    def test_snapshot_rollback_failure_preserves_unrestored_backup(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            old_paths = [directory / f"{name}.ply" for name in ("original", "predicted", "target")]
            old_paths.append(directory / "report.json")
            for index, path in enumerate(old_paths):
                path.write_bytes(f"old-{index}".encode())
            real_replace = os.replace
            calls = {"publish": False, "restore_target": False}

            def fail_publish_and_restore(source, destination):
                destination = Path(destination)
                source = Path(source)
                if destination.name == "predicted.ply" and source.name.startswith(".predicted.ply") and not calls["publish"]:
                    calls["publish"] = True
                    raise OSError("publish predicted failed")
                if destination.name == "target.ply" and source.name.startswith(".target.ply") and source.suffix == ".bak" and not calls["restore_target"]:
                    calls["restore_target"] = True
                    raise OSError("restore target failed")
                return real_replace(source, destination)

            with patch("genrecon.trainers.observation_texture_decoder.os.replace", side_effect=fail_publish_and_restore):
                with self.assertRaisesRegex(RuntimeError, "publish predicted failed.*restore target failed"):
                    ObservationTextureDecoderTrainer.publish_snapshot_artifacts(
                        directory, self._snapshot_payloads(), {"loss": 1.0}
                    )
            self.assertFalse((directory / "report.json").exists())
            self.assertEqual(len(list(directory.glob("*.bak"))), 2)
            target_backups = list(directory.glob(".target.ply.*.bak"))
            self.assertEqual(len(target_backups), 1)
            self.assertEqual(target_backups[0].read_bytes(), b"old-2")
            self.assertEqual(list(directory.glob("*.tmp")), [])

    @staticmethod
    def _snapshot_payloads():
        vertices = torch.tensor([[0.0, 0.0, 0.0]]).numpy()
        colors = {
            "original": torch.tensor([[10, 20, 30]], dtype=torch.uint8).numpy(),
            "predicted": torch.tensor([[40, 50, 60]], dtype=torch.uint8).numpy(),
            "target": torch.tensor([[70, 80, 90]], dtype=torch.uint8).numpy(),
        }
        return {
            name: (vertices, value) for name, value in colors.items()
        }

    def test_snapshot_transaction_restores_all_old_bytes_on_ply2_failure(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            old = {
                name: (directory / f"{name}.ply") for name in ("original", "predicted", "target")
            }
            old["report"] = directory / "report.json"
            for index, path in enumerate(old.values()):
                path.write_bytes(f"old-{index}".encode())
            real_replace = os.replace
            failed = [False]

            def fail_second_ply(source, destination):
                if Path(destination).name == "predicted.ply" and not failed[0]:
                    failed[0] = True
                    raise OSError("ply2 replace failed")
                return real_replace(source, destination)

            with patch("genrecon.trainers.observation_texture_decoder.os.replace", side_effect=fail_second_ply):
                with self.assertRaises(OSError):
                    ObservationTextureDecoderTrainer.publish_snapshot_artifacts(
                        directory, self._snapshot_payloads(), {"loss": 1.0}
                    )
            for index, path in enumerate(old.values()):
                self.assertEqual(path.read_bytes(), f"old-{index}".encode())
            self.assertEqual(list(directory.glob("*.tmp")), [])
            self.assertEqual(list(directory.glob("*.bak")), [])

    def test_snapshot_transaction_restores_all_old_bytes_on_ply3_failure(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            old_paths = [directory / f"{name}.ply" for name in ("original", "predicted", "target")]
            old_paths.append(directory / "report.json")
            for index, path in enumerate(old_paths):
                path.write_bytes(f"old-{index}".encode())
            real_replace = os.replace
            failed = [False]

            def fail_third_ply(source, destination):
                if Path(destination).name == "target.ply" and not failed[0]:
                    failed[0] = True
                    raise OSError("ply3 replace failed")
                return real_replace(source, destination)

            with patch("genrecon.trainers.observation_texture_decoder.os.replace", side_effect=fail_third_ply):
                with self.assertRaises(OSError):
                    ObservationTextureDecoderTrainer.publish_snapshot_artifacts(
                        directory, self._snapshot_payloads(), {"loss": 1.0}
                    )
            for index, path in enumerate(old_paths):
                self.assertEqual(path.read_bytes(), f"old-{index}".encode())
            self.assertEqual(list(directory.glob("*.tmp")), [])
            self.assertEqual(list(directory.glob("*.bak")), [])

    def test_snapshot_transaction_restores_all_old_bytes_on_report_failure(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            old_paths = [directory / f"{name}.ply" for name in ("original", "predicted", "target")]
            old_paths.append(directory / "report.json")
            for index, path in enumerate(old_paths):
                path.write_bytes(f"old-{index}".encode())
            real_replace = os.replace
            failed = [False]

            def fail_report(source, destination):
                if Path(destination).name == "report.json" and not failed[0]:
                    failed[0] = True
                    raise OSError("report replace failed")
                return real_replace(source, destination)

            with patch("genrecon.trainers.observation_texture_decoder.os.replace", side_effect=fail_report):
                with self.assertRaises(OSError):
                    ObservationTextureDecoderTrainer.publish_snapshot_artifacts(
                        directory, self._snapshot_payloads(), {"loss": 1.0}
                    )
            for index, path in enumerate(old_paths):
                self.assertEqual(path.read_bytes(), f"old-{index}".encode())
            self.assertEqual(list(directory.glob("*.tmp")), [])
            self.assertEqual(list(directory.glob("*.bak")), [])

    def test_first_snapshot_transaction_failure_leaves_no_formal_artifacts(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            real_replace = os.replace
            failed = [False]

            def fail_predicted(source, destination):
                if Path(destination).name == "predicted.ply" and not failed[0]:
                    failed[0] = True
                    raise OSError("first publish failed")
                return real_replace(source, destination)

            with patch("genrecon.trainers.observation_texture_decoder.os.replace", side_effect=fail_predicted):
                with self.assertRaises(OSError):
                    ObservationTextureDecoderTrainer.publish_snapshot_artifacts(
                        directory, self._snapshot_payloads(), {"loss": 1.0}
                    )
            self.assertEqual(list(directory.iterdir()), [])

    def test_snapshot_transaction_publishes_report_last_as_complete_marker(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            ObservationTextureDecoderTrainer.publish_snapshot_artifacts(
                directory, self._snapshot_payloads(), {"loss": 1.0}
            )
            self.assertEqual(
                {path.name for path in directory.iterdir()},
                {"original.ply", "predicted.ply", "target.ply", "report.json"},
            )
            self.assertTrue(json.loads((directory / "report.json").read_text())["complete"])
            self.assertEqual(list(directory.glob("*.tmp")), [])
            self.assertEqual(list(directory.glob("*.bak")), [])

    def test_profile_runs_exact_mocked_schedule(self):
        trainer = object.__new__(ObservationTextureDecoderTrainer)
        trainer.max_steps = 2
        trainer.step = 0
        trainer.load_data = MagicMock(side_effect=[["first"], ["second"]])
        trainer.run_step = MagicMock(
            side_effect=[
                {"loss": {"loss": 1.0}, "status": {"finite": True}},
                {"loss": {"loss": 0.5}, "status": {"finite": True}},
            ]
        )
        profiler = MagicMock()
        profiler.__enter__.return_value = profiler
        profiler.__exit__.return_value = False
        with tempfile.TemporaryDirectory() as root:
            trainer.output_dir = root
            with (
                patch("torch.profiler.schedule", return_value=object()),
                patch("torch.profiler.tensorboard_trace_handler", return_value=MagicMock()),
                patch("torch.profiler.profile", return_value=profiler),
                patch("torch.cuda.synchronize"),
                patch("torch.cuda.reset_peak_memory_stats"),
                patch("torch.cuda.max_memory_allocated", return_value=10 * 1024**2),
                patch("torch.cuda.max_memory_reserved", return_value=12 * 1024**2),
                patch("time.perf_counter", side_effect=[10.0, 12.0]),
            ):
                trainer.profile(wait=0, warmup=0, active=1)
            summary = json.loads((Path(root) / "profile_summary.json").read_text())
        self.assertEqual(trainer.run_step.call_args_list, [call(["first"]), call(["second"])])
        self.assertEqual(summary["steps"], 2)
        self.assertEqual(summary["profiled_steps"], 1)
        self.assertEqual(summary["peak_reserved_mb"], 12.0)

    def test_validator_parser_exposes_required_arguments(self):
        parser = build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])
        args = parser.parse_args(
            [
                "--config", "config.json",
                "--cache-dir", "cache",
                "--part-name", "chunk_007",
                "--output", "smoke.json",
            ]
        )
        self.assertEqual(args.part_name, "chunk_007")


if __name__ == "__main__":
    unittest.main()
