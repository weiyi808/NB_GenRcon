import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from easydict import EasyDict as edict

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "texture_refinement" / "observation_decoder_injection_512.json"
DECODER_CONFIG = ROOT / "configs" / "scvae" / "tex_vae_next_dc_f16c32_fp16_ft_512.json"
LAUNCHER = ROOT / "train_observation_texture_decoder_chunk007.sh"


class ObservationTextureConfigTests(unittest.TestCase):
    def test_setup_rng_uses_base_seed_plus_rank_for_all_rngs(self) -> None:
        import train

        with patch.object(train.torch, "manual_seed") as torch_seed, patch.object(
            train.torch.cuda, "manual_seed_all"
        ) as cuda_seed, patch.object(train.np.random, "seed") as numpy_seed, patch.object(
            train.random, "seed"
        ) as python_seed:
            train.setup_rng(3, base_seed=41)
        torch_seed.assert_called_once_with(44)
        cuda_seed.assert_called_once_with(44)
        numpy_seed.assert_called_once_with(44)
        python_seed.assert_called_once_with(44)

    def test_setup_rng_rejects_seed_out_of_uint32_and_rank_overflow(self) -> None:
        import train

        with patch.object(train.torch, "manual_seed"), patch.object(
            train.torch.cuda, "manual_seed_all"
        ), patch.object(train.np.random, "seed"), patch.object(train.random, "seed"):
            train.setup_rng(0, base_seed=2**32 - 1)
            with self.assertRaises(ValueError):
                train.setup_rng(1, base_seed=2**32 - 1)
            with self.assertRaises(ValueError):
                train.setup_rng(0, base_seed=2**32)
            with self.assertRaises(ValueError):
                train.setup_rng(0, base_seed=True)

    def test_find_ckpt_uses_latest_complete_strict_checkpoint(self) -> None:
        import train

        with tempfile.TemporaryDirectory() as directory:
            ckpt_dir = Path(directory) / "ckpts"
            ckpt_dir.mkdir()
            for name in (
                "model_step0000500.pt",
                "model_ema0.9999_step0000500.pt",
                "misc_step0000500.pt",
            ):
                (ckpt_dir / name).write_bytes(b"complete")
            for name in (
                "model_step0000600.pt",
                "misc_step0000600.pt",
                "misc_extra_step0009999.pt",
            ):
                (ckpt_dir / name).write_bytes(b"incomplete")

            cfg = edict(
                load_dir=directory,
                ckpt="latest",
                models={"model": {}},
                trainer={"args": {}},
            )
            train.find_ckpt(cfg)
            self.assertEqual(cfg.load_ckpt, 500)

    def test_find_ckpt_returns_no_resume_when_no_complete_checkpoint_exists(self) -> None:
        import train

        with tempfile.TemporaryDirectory() as directory:
            ckpt_dir = Path(directory) / "ckpts"
            ckpt_dir.mkdir()
            (ckpt_dir / "misc_step0000500.pt").write_bytes(b"incomplete")
            cfg = edict(
                load_dir=directory,
                ckpt="latest",
                models={"model": {}},
                trainer={"args": {}},
            )
            train.find_ckpt(cfg)
            self.assertIsNone(cfg.load_ckpt)

    def test_checkpoint_inventory_counts_model_or_ema_only_artifacts(self) -> None:
        import train

        with tempfile.TemporaryDirectory() as directory:
            ckpt_dir = Path(directory) / "ckpts"
            ckpt_dir.mkdir()
            (ckpt_dir / "model_step0000600.pt").write_bytes(b"model only")
            (ckpt_dir / "model_ema0.9999_step0000700.pt").write_bytes(b"ema only")
            inventory = train.checkpoint_inventory(
                {"models": {"model": {}}, "trainer": {"args": {}}}, directory
            )
            self.assertEqual(inventory["all_steps"], (600, 700))
            self.assertEqual(inventory["complete_steps"], ())

    def test_three_stage_config_contract_and_exact_decoder_architecture(self) -> None:
        with CONFIG.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
        with DECODER_CONFIG.open("r", encoding="utf-8") as stream:
            decoder_config = json.load(stream)

        model = config["models"]["model"]
        self.assertEqual(model["name"], "ObservationInjectedTextureDecoder")
        args = model["args"]
        self.assertEqual(args["decoder_args"], decoder_config["models"]["decoder"]["args"])
        self.assertIsNone(args["decoder_checkpoint"])
        self.assertIsNone(args["decoder_checkpoint_sha256"])
        self.assertEqual(args["observation_channels"], 128)
        self.assertEqual(args["hidden_channels"], 128)
        self.assertEqual(args["enabled_stages"], [256, 128, 64])

        self.assertEqual(
            config["dataset"],
            {"name": "ObservationTextureDecoderCacheDataset", "args": {}},
        )
        trainer = config["trainer"]
        self.assertEqual(trainer["name"], "ObservationTextureDecoderTrainer")
        trainer_args = trainer["args"]
        self.assertEqual(trainer_args["batch_size_per_gpu"], 1)
        self.assertEqual(trainer_args["batch_split"], 1)
        self.assertEqual(trainer_args["max_steps"], 2000)
        self.assertEqual(trainer_args["mix_precision_mode"], "amp")
        self.assertEqual(trainer_args["mix_precision_dtype"], "float16")
        self.assertEqual(trainer_args["grad_clip"], 1.0)
        self.assertEqual(trainer_args["i_sample"], 500)
        self.assertEqual(trainer_args["i_save"], 500)
        self.assertEqual(trainer_args["optimizer"], {
            "name": "AdamW",
            "args": {"lr": 1e-4, "weight_decay": 0.01},
        })
        self.assertEqual(trainer_args["loss_weights"], {
            "rgb_weight": 1.0,
            "gradient_weight": 0.5,
            "outside_support_weight": 2.0,
            "residual_weight": 0.001,
            "gate_weight": 0.01,
            "pbr_weight": 10.0,
        })

    def test_launcher_syntax_help_and_exact_modes(self) -> None:
        syntax = subprocess.run(
            ["bash", "-n", str(LAUNCHER)], capture_output=True, text=True
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)
        result = subprocess.run(
            ["bash", str(LAUNCHER), "--help"], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for mode in (
            "capture", "build", "smoke", "profile", "train",
            "ablate64", "ablate128", "ablateall", "all",
        ):
            self.assertIn(mode, result.stdout)
        self.assertIn("CUDA_VISIBLE_DEVICES", result.stdout)
        self.assertIn('--seed "$SEED"', LAUNCHER.read_text(encoding="utf-8"))

    @staticmethod
    def _sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _launcher_env(
        self, root: Path, *, valid_bundle: bool = False, part_name: str = "chunk_007"
    ) -> dict[str, str]:
        scene = root / "scene"
        scene.mkdir()
        build_scene = root / "build_scene"
        build_scene.mkdir()
        for name in ("ss.pt", "shape.pt", "tex.pt", "observation.pt"):
            (root / name).write_bytes(name.encode("ascii"))
        checkpoint = root / "decoder.pt"
        checkpoint.write_bytes(b"verified decoder")
        metadata_dir = root / "cache"
        metadata_dir.mkdir()
        if valid_bundle:
            from genrecon.tests.test_observation_texture_decoder_dataset import (
                ObservationTextureDecoderDatasetTests,
            )

            ObservationTextureDecoderDatasetTests()._write_bundle(metadata_dir, part_name)
        else:
            (metadata_dir / f"{part_name}.decoder_input.pt").write_bytes(b"decoder input")
            (metadata_dir / f"{part_name}.observation_pyramid.pt").write_bytes(b"pyramid")
        raw_dir = root / "raw_capture"
        raw_dir.mkdir()
        (raw_dir / f"{part_name}.decoder_input.pt").write_bytes(b"decoder input")
        (raw_dir / f"{part_name}.decoder.pt").write_bytes(b"decoder weights")
        metadata = {
            "schema_version": 1,
            "part_name": part_name,
            "decoder_input_file": f"{part_name}.decoder_input.pt",
            "decoder_input_sha256": "a" * 64,
            "observation_pyramid_file": f"{part_name}.observation_pyramid.pt",
            "observation_pyramid_sha256": "b" * 64,
            "source_digests": {},
            "decoder_checkpoint_path": str(checkpoint.resolve()),
            "decoder_checkpoint_sha256": self._sha(checkpoint),
            "decoder_config_path": str(DECODER_CONFIG.resolve()),
            "decoder_config_sha256": self._sha(DECODER_CONFIG),
        }
        if not valid_bundle:
            (metadata_dir / f"{part_name}.metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
        result_root = root / "results"
        return {
            **os.environ,
            "SCENE_INPUT": str(scene),
            "SCENE_MODE": "Scannet_iphone",
            "SS_CKPT": str(root / "ss.pt"),
            "SHAPE_CKPT": str(root / "shape.pt"),
            "TEX_CKPT": str(root / "tex.pt"),
            "OBSERVATION_CACHE": str(root / "observation.pt"),
            "DECODER_CONFIG": str(DECODER_CONFIG),
            "CONFIG": str(CONFIG),
            "CACHE_DIR": str(metadata_dir),
            "RECON_OUTPUT_DIR": str(root / "reconstruction"),
            "BUILD_SCENE_DIR": str(build_scene),
            "RAW_CAPTURE_DIR": str(raw_dir),
            "RESULT_PREFIX": str(result_root),
            "PYTHON": sys.executable,
            "DRY_RUN": "1",
            "SEED": "42",
            "PART_NAME": part_name,
        }

    @staticmethod
    def _write_complete_checkpoint_set(output_dir: Path, step: int = 500) -> None:
        runtime = json.loads((output_dir / "runtime_config.json").read_text())
        (output_dir / "ckpts").mkdir(parents=True, exist_ok=True)
        model_names = runtime["models"].keys()
        ema_rate = runtime["trainer"]["args"].get("ema_rate", 0.9999)
        for name in model_names:
            (output_dir / "ckpts" / f"{name}_step{step:07d}.pt").write_bytes(b"model")
            (output_dir / "ckpts" / f"{name}_ema{ema_rate}_step{step:07d}.pt").write_bytes(b"ema")
        (output_dir / "ckpts" / f"misc_step{step:07d}.pt").write_bytes(b"misc")

    @staticmethod
    def _mock_external_python(root: Path) -> tuple[Path, Path]:
        wrapper = root / "mock_python.sh"
        log = root / "mock_external.log"
        wrapper.write_text(
            """#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "-" ]]; then
  exec "$REAL_PYTHON" "$@"
fi
case "${1:-}" in
  *validate_observation_texture_decoder.py|*train.py)
    config=""
    for ((index = 1; index <= $#; index++)); do
      if [[ "${!index}" == "--config" ]]; then
        next=$((index + 1))
        config="${!next}"
      fi
    done
    [[ -f "$config" ]] || { printf 'missing config: %s\\n' "$config" >&2; exit 91; }
    printf '%s\\n' "$config" >> "$MOCK_LOG"
    exit 0
    ;;
esac
exec "$REAL_PYTHON" "$@"
""",
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
        return wrapper, log

    def test_clean_cwd_empty_pythonpath_smoke_imports_project(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env = self._launcher_env(Path(directory), valid_bundle=True)
            env["PYTHONPATH"] = ""
            result = subprocess.run(
                ["bash", str(LAUNCHER), "smoke"],
                env=env,
                cwd="/tmp",
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("verified bundle", result.stdout)
            self.assertIn(
                'export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"',
                LAUNCHER.read_text(encoding="utf-8"),
            )

    def test_part_name_is_validated_before_derived_paths_and_index_is_not_hardcoded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            invalid_env = self._launcher_env(Path(directory))
            invalid_env["PART_NAME"] = "chunk_../"
            invalid = subprocess.run(
                ["bash", str(LAUNCHER), "capture"],
                env=invalid_env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("part_name", invalid.stderr.lower())

            valid_root = Path(directory) / "chunk008"
            valid_root.mkdir()
            valid_env = self._launcher_env(valid_root, part_name="chunk_008")
            valid = subprocess.run(
                ["bash", str(LAUNCHER), "capture"],
                env=valid_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertIn("--capture_texture_decoder_chunk 8", valid.stdout)
            self.assertIn("chunk_008.decoder_input.pt", valid.stdout)

    def test_dry_run_modes_have_mode_specific_runtime_assertions(self) -> None:
        mode_runtime_dirs = {
            "capture": (),
            "build": (),
            "smoke": ("results_smoke",),
            "profile": ("results_profile",),
            "train": ("results_train",),
            "ablate64": ("results_ablate64",),
            "ablate128": ("results_ablate128",),
            "ablateall": ("results_ablateall",),
            "all": ("results_smoke", "results_profile", "results_train"),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode, runtime_dirs in mode_runtime_dirs.items():
                mode_root = root / mode
                mode_root.mkdir()
                env = self._launcher_env(mode_root, valid_bundle=True)
                result = subprocess.run(
                    ["bash", str(LAUNCHER), mode],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("command", result.stdout.lower())
                for runtime_dir in runtime_dirs:
                    output_dir = mode_root / runtime_dir
                    runtime_path = output_dir / "runtime_config.json"
                    fingerprint_path = output_dir / "runtime_fingerprints.json"
                    self.assertTrue(runtime_path.is_file(), f"missing runtime for {mode}")
                    self.assertTrue(fingerprint_path.is_file(), f"missing fingerprint for {mode}")
                    self.assertEqual(
                        json.loads(fingerprint_path.read_text())["runtime_config_sha256"],
                        self._sha(runtime_path),
                    )
                    self.assertEqual(list(output_dir.glob(".runtime_config.candidate.*")), [])
                    self.assertEqual(list(output_dir.glob(".runtime_fingerprint.candidate.*")), [])

    def test_smoke_publishes_formal_runtime_before_external_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self._launcher_env(root, valid_bundle=True)
            wrapper, log = self._mock_external_python(root)
            env.update({
                "DRY_RUN": "0",
                "PYTHON": str(wrapper),
                "REAL_PYTHON": sys.executable,
                "MOCK_LOG": str(log),
            })
            result = subprocess.run(
                ["bash", str(LAUNCHER), "smoke"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output_dir = root / "results_smoke"
            runtime_path = output_dir / "runtime_config.json"
            fingerprint_path = output_dir / "runtime_fingerprints.json"
            self.assertTrue(runtime_path.is_file())
            self.assertTrue(fingerprint_path.is_file())
            self.assertEqual(
                json.loads(fingerprint_path.read_text())["runtime_config_sha256"], self._sha(runtime_path)
            )
            self.assertEqual(log.read_text().splitlines(), [str(runtime_path)])
            self.assertEqual(list(output_dir.glob(".runtime_config.candidate.*")), [])
            self.assertEqual(list(output_dir.glob(".runtime_fingerprint.candidate.*")), [])
            old_runtime = runtime_path.read_bytes()
            failed_env = dict(env)
            failed_env["DECODER_LAUNCHER_TEST_FAIL_FINGERPRINT_PUBLISH"] = "1"
            failed = subprocess.run(
                ["bash", str(LAUNCHER), "smoke"],
                env=failed_env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(runtime_path.read_bytes(), old_runtime)
            self.assertEqual(log.read_text().splitlines(), [str(runtime_path)])

    def test_profile_publishes_formal_runtime_before_external_command(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self._launcher_env(root, valid_bundle=True)
            wrapper, log = self._mock_external_python(root)
            env.update({
                "DRY_RUN": "0",
                "PYTHON": str(wrapper),
                "REAL_PYTHON": sys.executable,
                "MOCK_LOG": str(log),
            })
            result = subprocess.run(
                ["bash", str(LAUNCHER), "profile"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            output_dir = root / "results_profile"
            runtime_path = output_dir / "runtime_config.json"
            fingerprint_path = output_dir / "runtime_fingerprints.json"
            self.assertTrue(runtime_path.is_file())
            self.assertTrue(fingerprint_path.is_file())
            self.assertEqual(
                json.loads(fingerprint_path.read_text())["runtime_config_sha256"], self._sha(runtime_path)
            )
            self.assertEqual(log.read_text().splitlines(), [str(runtime_path)])
            self.assertEqual(list(output_dir.glob(".runtime_config.candidate.*")), [])
            self.assertEqual(list(output_dir.glob(".runtime_fingerprint.candidate.*")), [])

    def test_runtime_fingerprint_binds_config_and_runtime_digest(self) -> None:
        mutations = (
            ("optimizer", lambda config: config["trainer"]["args"]["optimizer"]["args"].update(lr=2e-4)),
            ("loss", lambda config: config["trainer"]["args"]["loss_weights"].update(rgb_weight=2.0)),
            ("model", lambda config: config["models"]["model"]["args"].update(hidden_channels=129)),
        )
        for label, mutate in mutations:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                env = self._launcher_env(root, valid_bundle=True)
                config_path = root / "runtime_source_config.json"
                config = json.loads(CONFIG.read_text())
                config_path.write_text(json.dumps(config), encoding="utf-8")
                env["CONFIG"] = str(config_path)
                initial = subprocess.run(
                    ["bash", str(LAUNCHER), "train"],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(initial.returncode, 0, initial.stderr)
                output_dir = root / "results_train"
                self._write_complete_checkpoint_set(output_dir)
                fingerprint = json.loads((output_dir / "runtime_fingerprints.json").read_text())
                self.assertIn("config_sha256", fingerprint)
                self.assertIn("runtime_config_sha256", fingerprint)
                self.assertEqual(
                    fingerprint["runtime_config_sha256"], self._sha(output_dir / "runtime_config.json")
                )
                mutate(config)
                config_path.write_text(json.dumps(config), encoding="utf-8")
                resumed = subprocess.run(
                    ["bash", str(LAUNCHER), "train", "--resume"],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(resumed.returncode, 0)
                self.assertIn("fingerprint", resumed.stderr.lower())

    def test_resume_rejection_preserves_formal_files_and_cleans_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self._launcher_env(root, valid_bundle=True)
            config_path = root / "runtime_source_config.json"
            config = json.loads(CONFIG.read_text())
            config_path.write_text(json.dumps(config), encoding="utf-8")
            env["CONFIG"] = str(config_path)
            initial = subprocess.run(
                ["bash", str(LAUNCHER), "train"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(initial.returncode, 0, initial.stderr)
            output_dir = root / "results_train"
            self._write_complete_checkpoint_set(output_dir)
            old_runtime = (output_dir / "runtime_config.json").read_bytes()
            old_fingerprint = (output_dir / "runtime_fingerprints.json").read_bytes()
            config["trainer"]["args"]["optimizer"]["args"]["lr"] = 2e-4
            config_path.write_text(json.dumps(config), encoding="utf-8")

            rejected = subprocess.run(
                ["bash", str(LAUNCHER), "train", "--resume"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("fingerprint", rejected.stderr.lower())
            self.assertEqual((output_dir / "runtime_config.json").read_bytes(), old_runtime)
            self.assertEqual((output_dir / "runtime_fingerprints.json").read_bytes(), old_fingerprint)
            self.assertEqual(list(output_dir.glob(".runtime_config.candidate.*")), [])
            self.assertEqual(list(output_dir.glob(".runtime_fingerprint.candidate.*")), [])
            self.assertFalse((root / "results_train.launcher.lock").exists())

    def test_publish_failure_rolls_back_formal_runtime_and_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self._launcher_env(root, valid_bundle=True)
            initial = subprocess.run(
                ["bash", str(LAUNCHER), "train"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(initial.returncode, 0, initial.stderr)
            output_dir = root / "results_train"
            self._write_complete_checkpoint_set(output_dir)
            old_runtime = (output_dir / "runtime_config.json").read_bytes()
            old_fingerprint = (output_dir / "runtime_fingerprints.json").read_bytes()
            failing_env = dict(env)
            failing_env["DECODER_LAUNCHER_TEST_FAIL_FINGERPRINT_PUBLISH"] = "1"
            failed = subprocess.run(
                ["bash", str(LAUNCHER), "train", "--resume"],
                env=failing_env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("fingerprint", failed.stderr.lower())
            self.assertEqual((output_dir / "runtime_config.json").read_bytes(), old_runtime)
            self.assertEqual((output_dir / "runtime_fingerprints.json").read_bytes(), old_fingerprint)
            self.assertEqual(list(output_dir.glob(".runtime_config.candidate.*")), [])
            self.assertEqual(list(output_dir.glob(".runtime_fingerprint.candidate.*")), [])
            self.assertFalse((root / "results_train.launcher.lock").exists())

            rollback_failure_env = dict(env)
            rollback_failure_env["DECODER_LAUNCHER_TEST_FAIL_FINGERPRINT_PUBLISH"] = "1"
            rollback_failure_env["DECODER_LAUNCHER_TEST_FAIL_ROLLBACK_RUNTIME"] = "1"
            rollback_failed = subprocess.run(
                ["bash", str(LAUNCHER), "train", "--resume"],
                env=rollback_failure_env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(rollback_failed.returncode, 0)
            self.assertIn("rollback incomplete", rollback_failed.stderr.lower())
            self.assertFalse((output_dir / "runtime_config.json").exists())
            self.assertFalse((output_dir / "runtime_fingerprints.json").exists())
            runtime_backups = list(output_dir.glob(".runtime_config.json.bak.*"))
            self.assertTrue(runtime_backups)
            self.assertEqual(runtime_backups[0].read_bytes(), old_runtime)
            self.assertEqual(list(output_dir.glob(".runtime_config.candidate.*")), [])
            self.assertEqual(list(output_dir.glob(".runtime_fingerprint.candidate.*")), [])
            self.assertFalse((root / "results_train.launcher.lock").exists())

    def test_pseudo_hash_bundle_is_rejected_before_runtime_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self._launcher_env(root, valid_bundle=False)
            result = subprocess.run(
                ["bash", str(LAUNCHER), "smoke"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("digest", result.stderr.lower())
            self.assertFalse(list(root.glob("results*/runtime_config.json")))

    def test_uri_schemes_are_rejected_before_path_resolution(self) -> None:
        for uri in ("file:/tmp", "s3:bucket", "https://example.invalid/cache"):
            with self.subTest(uri=uri), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                env = self._launcher_env(root)
                env["SCENE_INPUT"] = uri
                result = subprocess.run(
                    ["bash", str(LAUNCHER), "capture"],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("uri", result.stderr.lower())

    def test_raw_capture_dir_controls_capture_and_build_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self._launcher_env(root)
            raw_dir = root / "alternate_raw"
            raw_dir.mkdir()
            (raw_dir / "chunk_007.decoder_input.pt").write_bytes(b"raw input")
            (raw_dir / "chunk_007.decoder.pt").write_bytes(b"raw weights")
            env["RAW_CAPTURE_DIR"] = str(raw_dir)
            env.pop("RAW_DECODER_INPUT", None)
            env.pop("DECODER_WEIGHTS", None)

            capture = subprocess.run(
                ["bash", str(LAUNCHER), "capture"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(capture.returncode, 0, capture.stderr)
            self.assertIn(str(raw_dir / "chunk_007.decoder_input.pt"), capture.stdout)
            self.assertIn(str(raw_dir / "chunk_007.decoder.pt"), capture.stdout)

            build = subprocess.run(
                ["bash", str(LAUNCHER), "build"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            self.assertIn(str(raw_dir / "chunk_007.decoder_input.pt"), build.stdout)
            self.assertIn(str(raw_dir / "chunk_007.decoder.pt"), build.stdout)

    def test_relative_paths_resolve_from_launcher_root_and_are_printed(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            env = self._launcher_env(root, valid_bundle=True)
            for key in (
                "SCENE_INPUT", "SS_CKPT", "SHAPE_CKPT", "TEX_CKPT",
                "OBSERVATION_CACHE", "DECODER_CONFIG", "RECON_OUTPUT_DIR",
                "CACHE_DIR", "RAW_CAPTURE_DIR", "BUILD_SCENE_DIR", "RESULT_PREFIX",
            ):
                env[key] = str(Path(env[key]).relative_to(ROOT))
            result = subprocess.run(
                ["bash", str(LAUNCHER), "smoke"],
                env=env,
                cwd="/",
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"scene={root / 'scene'}", result.stdout)
            self.assertIn(f"cache={root / 'cache'}", result.stdout)
            self.assertIn(str((root / "results_smoke" / "runtime_config.json").resolve()), result.stdout)
            for label in (
                "ss_checkpoint=", "texture_flow_checkpoint=", "accepted_observation_cache=",
                "decoder_config=", "raw_capture_dir=", "raw_decoder_input=",
                "raw_decoder_weights=", "output_root=", "scene_dir=", "build_scene_dir=",
                "cache_dir=", "results_root=",
            ):
                self.assertIn(label, result.stdout)

    def test_resume_fingerprint_mismatch_and_nonempty_profile_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self._launcher_env(root, valid_bundle=True)
            train_dir = root / "results_train"
            (train_dir / "ckpts").mkdir(parents=True)
            (train_dir / "runtime_config.json").parent.mkdir(parents=True, exist_ok=True)
            (train_dir / "runtime_config.json").write_text("{}", encoding="utf-8")
            (train_dir / "ckpts").mkdir(parents=True, exist_ok=True)
            (train_dir / "ckpts" / "misc_step0000500.pt").write_bytes(b"checkpoint")
            (train_dir / "runtime_fingerprints.json").write_text("{}", encoding="utf-8")
            mismatch = subprocess.run(
                ["bash", str(LAUNCHER), "train", "--resume"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(mismatch.returncode, 0)
            self.assertIn("complete checkpoint", mismatch.stderr.lower())

            profile_dir = root / "results_profile"
            profile_dir.mkdir(parents=True)
            profile = subprocess.run(
                ["bash", str(LAUNCHER), "profile"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(profile.returncode, 0)
            self.assertIn("already exists", profile.stderr.lower())

            invalid_seed = dict(env)
            invalid_seed["SEED"] = "-1"
            seed_result = subprocess.run(
                ["bash", str(LAUNCHER), "smoke"],
                env=invalid_seed,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(seed_result.returncode, 0)
            self.assertIn("seed", seed_result.stderr.lower())

            too_large_seed = dict(env)
            too_large_seed["SEED"] = str(2**32)
            too_large_result = subprocess.run(
                ["bash", str(LAUNCHER), "smoke"],
                env=too_large_seed,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(too_large_result.returncode, 0)
            self.assertIn("seed", too_large_result.stderr.lower())

    def test_profile_directory_reservation_is_atomic_under_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self._launcher_env(root, valid_bundle=True)
            first = subprocess.Popen(
                ["bash", str(LAUNCHER), "profile"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            second = subprocess.Popen(
                ["bash", str(LAUNCHER), "profile"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            first_out, first_err = first.communicate(timeout=120)
            second_out, second_err = second.communicate(timeout=120)
            results = [(first.returncode, first_out, first_err), (second.returncode, second_out, second_err)]
            self.assertEqual(sum(returncode == 0 for returncode, _, _ in results), 1)
            self.assertEqual(sum(returncode != 0 for returncode, _, _ in results), 1)
            self.assertIn("already exists", next(err for code, _, err in results if code != 0))

    def test_train_directory_lock_serializes_concurrent_dry_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = self._launcher_env(root, valid_bundle=True)
            env["DECODER_LAUNCHER_TEST_HOLD_LOCK_SECS"] = "1"
            first = subprocess.Popen(
                ["bash", str(LAUNCHER), "train"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            second = subprocess.Popen(
                ["bash", str(LAUNCHER), "train"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            first_out, first_err = first.communicate(timeout=120)
            second_out, second_err = second.communicate(timeout=120)
            results = [(first.returncode, first_out, first_err), (second.returncode, second_out, second_err)]
            self.assertEqual(sum(returncode == 0 for returncode, _, _ in results), 1)
            self.assertEqual(sum(returncode != 0 for returncode, _, _ in results), 1)
            self.assertIn("lock", next(err for code, _, err in results if code != 0).lower())
            self.assertEqual(list((root / "results_train").glob(".runtime_config.candidate.*")), [])
            self.assertEqual(list((root / "results_train").glob(".runtime_fingerprint.candidate.*")), [])

    def test_unknown_mode_is_nonzero(self) -> None:
        result = subprocess.run(
            ["bash", str(LAUNCHER), "unknown"], capture_output=True, text=True
        )
        self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
