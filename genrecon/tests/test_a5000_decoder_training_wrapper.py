import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from genrecon.tests.test_observation_texture_decoder_dataset import (
    ObservationTextureDecoderDatasetTests,
)


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "03_chunk007_A5000_观测解码器训练.sh"
CONFIG = ROOT / "configs" / "texture_refinement" / "observation_decoder_injection_a5000.json"
CANONICAL_DECODER_CONFIG = ROOT / "configs" / "texture_refinement" / "observation_decoder_injection_512.json"
QUICK_DECODER_CONFIG = ROOT / "configs" / "scvae" / "tex_vae_trellis2_capture_quick.json"
QUICK_DECODER_CONFIG_SHA256 = "5db5f20a6dd599cc03274671633cbead807a01f997c652a4473f31a212f96744"


def run_wrapper(**overrides: object) -> subprocess.CompletedProcess[str]:
    def run(data_root: str, home_root: str) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": home_root,
            "TMPDIR": data_root,
            "LANG": "C",
            "LC_ALL": "C",
        }
        env.update(
            {
                "DRY_RUN": "1",
                "MODE": "train",
                "STAGES": "64",
                "MAX_STEPS": "20",
                "LEARNING_RATE": "0.0001",
                "RESUME": "0",
                "GPU_ID": "0",
                "SAMPLE_INTERVAL": "10",
                "SAVE_INTERVAL": "20",
                "PART_NAME": "chunk_007",
                "PYTHON": os.path.realpath(sys.executable),
                "DATA_ROOT": data_root,
            }
        )
        env.update({key: str(value) for key, value in overrides.items()})
        return subprocess.run(
            ["bash", str(SCRIPT)],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    if "DATA_ROOT" in overrides:
        with tempfile.TemporaryDirectory() as home_root:
            return run(str(overrides["DATA_ROOT"]), home_root)
    with tempfile.TemporaryDirectory() as data_root, tempfile.TemporaryDirectory() as home_root:
        return run(data_root, home_root)


def wrapper_env(data_root: Path, **overrides: object) -> dict[str, str]:
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(data_root / "home"),
        "TMPDIR": str(data_root),
        "LANG": "C",
        "LC_ALL": "C",
        "DRY_RUN": "0",
        "MODE": "train",
        "STAGES": "64",
        "MAX_STEPS": "20",
        "LEARNING_RATE": "0.0001",
        "RESUME": "0",
        "GPU_ID": "0",
        "SAMPLE_INTERVAL": "10",
        "SAVE_INTERVAL": "20",
        "PART_NAME": "chunk_007",
        "PYTHON": os.path.realpath(sys.executable),
        "DATA_ROOT": str(data_root),
    }
    env.update({key: str(value) for key, value in overrides.items()})
    return env


def run_wrapper_at(data_root: Path, **overrides: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT)],
        cwd=ROOT,
        env=wrapper_env(data_root, **overrides),
        text=True,
        capture_output=True,
        check=False,
    )


def run_wrapper_cli(
    data_root: Path,
    *arguments: str,
    **overrides: object,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *arguments],
        cwd=ROOT,
        env=wrapper_env(data_root, **overrides),
        text=True,
        capture_output=True,
        check=False,
    )


def write_executable(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def snapshot_tree(root: Path) -> dict[str, tuple[object, ...]]:
    snapshot = {}
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        mode = path.lstat().st_mode
        if path.is_symlink():
            snapshot[relative] = ("symlink", mode, os.readlink(path))
        elif path.is_dir():
            snapshot[relative] = ("directory", mode)
        elif path.is_file():
            snapshot[relative] = ("file", mode, path.read_bytes())
        else:
            snapshot[relative] = ("other", mode)
    return snapshot


def stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        process.terminate()
    try:
        process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate(timeout=5)


def write_valid_cache(root: Path, part_name: str = "chunk_007") -> tuple[Path, Path, Path]:
    fixture = ObservationTextureDecoderDatasetTests()
    metadata_path = fixture._write_bundle(root, part_name)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return (
        metadata_path,
        Path(metadata["decoder_checkpoint_path"]),
        Path(metadata["decoder_config_path"]),
    )


def write_runtime_template(root: Path, *, include_ema: bool = False) -> Path:
    template = json.loads(CONFIG.read_text(encoding="utf-8"))
    if include_ema:
        template["trainer"]["args"]["ema_rate"] = [0.9999]
    path = root / "runtime-template.json"
    path.write_text(json.dumps(template), encoding="utf-8")
    return path


def write_complete_checkpoint_set(runtime_path: Path, result_dir: Path, step: int) -> tuple[str, ...]:
    from train import checkpoint_required_files

    config = json.loads(runtime_path.read_text(encoding="utf-8"))
    names = checkpoint_required_files(config, step)
    checkpoint_dir = result_dir / "ckpts"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        torch.save({"artifact": name, "step": step}, checkpoint_dir / name)
    return names


class A5000DecoderTrainingWrapperTests(unittest.TestCase):
    def test_help_aliases_exit_zero_and_describe_the_operating_contract(self) -> None:
        required_sections = (
            "默认行为",
            "运行模式",
            "常用命令",
            "重要参数",
            "路径参数",
            "输出与恢复",
            "锁与失败恢复",
            "DRY_RUN",
        )
        required_values = (
            "MODE=train",
            "MODE=cache",
            "MODE=all",
            "STAGES=64",
            "128,64",
            "256,128,64",
            "DECODER_CONFIG",
            "RESUME=1",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for alias in ("-h", "--help"):
                with self.subTest(alias=alias):
                    result = run_wrapper_cli(root, alias)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stderr, "")
                    for text in (*required_sections, *required_values):
                        self.assertIn(text, result.stdout)

    def test_help_exits_before_environment_validation_or_python_execution(self) -> None:
        hostile_body = """#!/usr/bin/env python3
import os
from pathlib import Path

Path(os.environ["HELP_MARKER"]).write_text("executed", encoding="utf-8")
raise SystemExit(91)
"""
        invalid_cases = (
            ("MODE", "invalid"),
            ("STAGES", "invalid"),
            ("MAX_STEPS", "0"),
            ("LEARNING_RATE", "0"),
            ("RESUME", "2"),
            ("GPU_ID", "-1"),
            ("PART_NAME", "invalid"),
            ("DATA_ROOT", ""),
            ("OUTPUT_ROOT", "s3://bucket/output"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hostile_python = write_executable(root / "hostile-python", hostile_body)
            missing_python = root / "missing-python"
            for alias in ("-h", "--help"):
                for name, value in invalid_cases:
                    with self.subTest(alias=alias, name=name):
                        marker = root / f"help-marker-{alias.lstrip('-')}-{name}"
                        result = run_wrapper_cli(
                            root,
                            alias,
                            PYTHON=hostile_python,
                            HELP_MARKER=marker,
                            **{name: value},
                        )
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertFalse(marker.exists())
                with self.subTest(alias=alias, name="missing PYTHON"):
                    result = run_wrapper_cli(root, alias, PYTHON=missing_python)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertFalse(missing_python.exists())

    def test_help_creates_no_runtime_result_or_lock_artifacts(self) -> None:
        for alias in ("-h", "--help"):
            with self.subTest(alias=alias), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "home").mkdir()
                hostile_python = write_executable(
                    root / "hostile-python",
                    "#!/usr/bin/env bash\nprintf executed > \"$HELP_MARKER\"\nexit 91\n",
                )
                fixture = root / "existing-fixture"
                fixture.write_text("preserve me\n", encoding="utf-8")
                (root / "existing-link").symlink_to(fixture.name)
                marker = root / "help-marker"
                output_root = root / "output"
                cache_dir = root / "cache"
                observation_cache = root / "observations" / "chunk_007.pt"
                result_dir = root / "results"
                runtime_config = result_dir / "runtime.json"
                before = snapshot_tree(root)

                result = run_wrapper_cli(
                    root,
                    alias,
                    PYTHON=hostile_python,
                    HELP_MARKER=marker,
                    OUTPUT_ROOT=output_root,
                    CACHE_DIR=cache_dir,
                    OBSERVATION_CACHE=observation_cache,
                    RESULT_DIR=result_dir,
                    RUNTIME_CONFIG=runtime_config,
                    MODE="all",
                    DRY_RUN="0",
                )

                self.assertEqual(snapshot_tree(root), before)
                self.assertEqual(result.returncode, 0, result.stderr)
                for path in (
                    marker,
                    output_root,
                    cache_dir,
                    observation_cache,
                    result_dir,
                    runtime_config,
                    Path(f"{cache_dir}.launcher.lock"),
                    Path(f"{result_dir}.launcher.lock"),
                ):
                    self.assertFalse(path.exists(), path)

    def test_unknown_positional_argument_fails_with_usage_hint_before_work(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_dir = root / "results" / "observation_texture_decoder_chunk_007_a5000_64"
            result = run_wrapper_cli(
                root,
                "unexpected",
                PYTHON=root / "missing-python",
                RESULT_DIR=result_dir,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("unknown argument: unexpected", result.stderr)
            self.assertIn("--help", result.stderr)
            self.assertFalse(result_dir.exists())

    def test_quick_decoder_config_is_tracked_production_content(self) -> None:
        self.assertTrue(QUICK_DECODER_CONFIG.is_file())
        self.assertEqual(
            hashlib.sha256(QUICK_DECODER_CONFIG.read_bytes()).hexdigest(),
            QUICK_DECODER_CONFIG_SHA256,
        )

    def test_train_dry_run_prints_training_command_without_cache_commands(self) -> None:
        result = run_wrapper(MODE="train")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("train.py", result.stdout)
        self.assertNotIn("reconstruct_scene.py", result.stdout)
        self.assertNotIn(" capture", result.stdout)
        self.assertNotIn(" build", result.stdout)

    def test_cache_dry_run_prints_capture_and_build_without_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = write_executable(
                root / "fake-launcher.sh",
                "#!/usr/bin/env bash\nprintf 'unexpected execution\n' >&2\nexit 99\n",
            )
            result = run_wrapper(
                MODE="cache",
                BASE_LAUNCHER=launcher,
                DATA_ROOT=root,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("capture", result.stdout)
        self.assertIn(" build", result.stdout)
        self.assertNotIn("train.py", result.stdout)

    def test_cache_path_defaults_follow_output_root_and_part_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_root = root / "custom-output"
            launcher = write_executable(root / "fake-launcher.sh", "#!/usr/bin/env bash\nexit 0\n")
            result = run_wrapper(
                MODE="cache",
                BASE_LAUNCHER=launcher,
                DATA_ROOT=root,
                OUTPUT_ROOT=output_root,
                PART_NAME="chunk_008",
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(output_root), result.stdout)
        self.assertIn(
            str(output_root / "observation_texture_decoder_cache"), result.stdout
        )
        self.assertIn(
            str(output_root / "observation_texture_cache/chunk_008_nearest4.pt"),
            result.stdout,
        )

    def test_all_dry_run_orders_cache_then_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = root / "fake-launcher.sh"
            launcher.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            launcher.chmod(0o755)
            result = run_wrapper(MODE="all", BASE_LAUNCHER=launcher, DATA_ROOT=root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(result.stdout.index(" capture"), result.stdout.index(" build"))
        self.assertLess(result.stdout.index(" build"), result.stdout.index("train.py"))

    def test_non_dry_cache_delegates_capture_then_build_and_propagates_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "launcher.log"
            launcher = write_executable(
                root / "fake-launcher.sh",
                '''#!/usr/bin/env bash
printf '%s|%s|%s|%s|%s|%s|%s|%s|%s\n' "$1" "$PART_NAME" "$OUTPUT_ROOT" "$CACHE_DIR" "$SCENE_INPUT" "$SCENE_MODE" "$OBSERVATION_CACHE" "$CUDA_VISIBLE_DEVICES" "$DECODER_CONFIG" >> "$LAUNCH_LOG"
''',
            )
            result = run_wrapper_at(
                root,
                MODE="cache",
                BASE_LAUNCHER=launcher,
                LAUNCH_LOG=log,
                GPU_ID="1",
                SCENE_INPUT=root / "scene-input",
                SCENE_MODE="Iphone",
                SS_CKPT=root / "ss.pt",
                SHAPE_CKPT=root / "shape.pt",
                TEX_CKPT=root / "tex.pt",
                OBSERVATION_CACHE=root / "observation.pt",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                log.read_text(encoding="utf-8").splitlines(),
                [
                    "capture|chunk_007|%s|%s|%s|Iphone|%s|1|%s"
                    % (
                        root / "output/2F-DT-part01_zup",
                        root / "output/2F-DT-part01_zup/observation_texture_decoder_cache",
                        root / "scene-input",
                        root / "observation.pt",
                        QUICK_DECODER_CONFIG,
                    ),
                    "build|chunk_007|%s|%s|%s|%s|%s|1|%s"
                    % (
                        root / "output/2F-DT-part01_zup",
                        root / "output/2F-DT-part01_zup/observation_texture_decoder_cache",
                        root / "scene-input",
                        "Iphone",
                        root / "observation.pt",
                        QUICK_DECODER_CONFIG,
                    ),
                ],
            )

    def test_real_train_generates_runtime_config_and_preserves_template_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            metadata_path, checkpoint, decoder_config = write_valid_cache(cache)
            write_valid_cache(cache, "chunk_008")
            template = root / "template.json"
            template_data = json.loads(CONFIG.read_text(encoding="utf-8"))
            template_data["registry_marker"] = {"preserve": ["template", 7]}
            template.write_text(json.dumps(template_data), encoding="utf-8")
            train_log = root / "train.log"
            train_script = write_executable(
                root / "fake-train.sh",
                '''#!/usr/bin/env bash
''',
            )
            train_script.write_text(
                '''#!/usr/bin/env python3
import os
import sys

with open(os.environ["TRAIN_LOG"], "w", encoding="utf-8") as stream:
    stream.write("\\n".join(sys.argv[1:]) + "\\n")
    stream.write(f"PYTHONHASHSEED={os.environ['PYTHONHASHSEED']}\\n")
    stream.write(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}\\n")
    stream.write(f"PYTHONPATH={os.environ['PYTHONPATH']}\\n")
    stream.write(f"PYTORCH_CUDA_ALLOC_CONF={os.environ['PYTORCH_CUDA_ALLOC_CONF']}\\n")
''',
                encoding="utf-8",
            )
            result_dir = root / "results"
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=template,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
                STAGES="128,64",
                MAX_STEPS="33",
                LEARNING_RATE="0.0002",
                SAMPLE_INTERVAL="7",
                SAVE_INTERVAL="9",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            runtime = json.loads((result_dir / "runtime_config.json").read_text(encoding="utf-8"))
            model_args = runtime["models"]["model"]["args"]
            trainer_args = runtime["trainer"]["args"]
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            fingerprint = runtime["launcher_fingerprint"]
            self.assertEqual(runtime["registry_marker"], {"preserve": ["template", 7]})
            self.assertEqual(runtime["dataset"]["name"], template_data["dataset"]["name"])
            self.assertEqual(runtime["dataset"]["args"], {"part_names": ["chunk_007"]})
            self.assertEqual(model_args["enabled_stages"], [128, 64])
            self.assertEqual(model_args["decoder_checkpoint"], str(checkpoint.resolve()))
            self.assertEqual(model_args["decoder_checkpoint_sha256"], hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            self.assertEqual(
                fingerprint,
                {
                    "config_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
                    "decoder_checkpoint_sha256": metadata["decoder_checkpoint_sha256"],
                    "decoder_config_sha256": metadata["decoder_config_sha256"],
                    "decoder_input_sha256": metadata["decoder_input_sha256"],
                    "enabled_stages": [128, 64],
                    "learning_rate": 0.0002,
                    "observation_pyramid_sha256": metadata["observation_pyramid_sha256"],
                    "part_name": "chunk_007",
                    "schema_version": metadata["schema_version"],
                },
            )
            self.assertEqual(trainer_args["optimizer"]["args"]["lr"], 0.0002)
            self.assertEqual(trainer_args["max_steps"], 33)
            self.assertEqual(trainer_args["i_sample"], 7)
            self.assertEqual(trainer_args["i_save"], 9)
            self.assertEqual(trainer_args["batch_size_per_gpu"], 1)
            self.assertEqual(trainer_args["batch_split"], 1)
            self.assertEqual(trainer_args["num_workers_per_gpu"], 1)
            self.assertIsNone(trainer_args["mix_precision_mode"])
            train_args = train_log.read_text(encoding="utf-8").splitlines()
            self.assertIn("--ckpt", train_args)
            self.assertEqual(train_args[train_args.index("--ckpt") + 1], "none")
            self.assertEqual(train_args[train_args.index("--data_dir") + 1], str(cache.resolve()))
            self.assertIn("PYTHONHASHSEED=42", train_args)
            self.assertIn("CUDA_VISIBLE_DEVICES=0", train_args)
            self.assertIn("PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", train_args)
            self.assertTrue(decoder_config.is_file())

    def test_resume_requires_complete_checkpoint_and_selects_latest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            config_template = write_runtime_template(root, include_ema=True)
            train_log = root / "train.log"
            train_script = write_executable(
                root / "fake-train.sh",
                '''#!/usr/bin/env python3
import os
import sys

with open(os.environ["TRAIN_LOG"], "w", encoding="utf-8") as stream:
    stream.write("\\n".join(sys.argv[1:]) + "\\n")
''',
            )
            result_dir = root / "results"
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            runtime_path = result_dir / "runtime_config.json"
            runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            required = write_complete_checkpoint_set(runtime_path, result_dir, 10)
            partial_model = next(name for name in required if name.startswith("model_step"))
            for name in required:
                (result_dir / "ckpts" / name).unlink()
            (result_dir / "ckpts" / partial_model).write_bytes(b"partial")
            train_log.unlink()
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
                RESUME="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("complete checkpoint", result.stderr)
            self.assertFalse(train_log.exists())
            write_complete_checkpoint_set(runtime_path, result_dir, 10)
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
                RESUME="1",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            train_args = train_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(train_args[train_args.index("--ckpt") + 1], "latest")

    def test_unrelated_cache_bundle_does_not_change_resume_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            train_script = write_executable(
                root / "fake-train.py", "#!/usr/bin/env python3\n"
            )
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            runtime_path = result_dir / "runtime_config.json"
            first_runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            write_complete_checkpoint_set(runtime_path, result_dir, 10)
            write_valid_cache(cache, "chunk_008")
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                RESUME="1",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            resumed_runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            self.assertEqual(
                resumed_runtime["launcher_fingerprint"],
                first_runtime["launcher_fingerprint"],
            )
            self.assertEqual(
                resumed_runtime["dataset"]["args"]["part_names"], ["chunk_007"]
            )

    def test_corrupt_latest_complete_checkpoint_refuses_without_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            invocation_log = root / "trainer-invoked"
            train_script = write_executable(
                root / "fake-train.py",
                "#!/usr/bin/env python3\n"
                "import os\n"
                "from pathlib import Path\n"
                "Path(os.environ['INVOCATION_LOG']).write_text('invoked', encoding='utf-8')\n",
            )
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                INVOCATION_LOG=invocation_log,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            invocation_log.unlink()
            runtime_path = result_dir / "runtime_config.json"
            write_complete_checkpoint_set(runtime_path, result_dir, 10)
            latest_names = write_complete_checkpoint_set(runtime_path, result_dir, 20)
            (result_dir / "ckpts" / latest_names[0]).write_bytes(b"corrupt")
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                INVOCATION_LOG=invocation_log,
                RESUME="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("checkpoint integrity", result.stderr.lower())
            self.assertFalse(invocation_log.exists())

    def test_resume_rejects_recursive_result_symlink_without_touching_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            invocation_log = root / "trainer-invoked"
            train_script = write_executable(
                root / "fake-train.py",
                "#!/usr/bin/env python3\n"
                "import os\n"
                "from pathlib import Path\n"
                "Path(os.environ['INVOCATION_LOG']).write_text('invoked', encoding='utf-8')\n",
            )
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                INVOCATION_LOG=invocation_log,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            invocation_log.unlink()
            runtime_path = result_dir / "runtime_config.json"
            write_complete_checkpoint_set(runtime_path, result_dir, 10)
            outside = root / "outside.txt"
            outside_bytes = b"must remain untouched\n"
            outside.write_bytes(outside_bytes)
            nested = result_dir / "logs/archive"
            nested.mkdir(parents=True)
            (nested / "external").symlink_to(outside)
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                INVOCATION_LOG=invocation_log,
                RESUME="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("symlink", result.stderr.lower())
            self.assertEqual(outside.read_bytes(), outside_bytes)
            self.assertFalse(invocation_log.exists())

    def test_dry_resume_runs_read_only_fingerprint_and_checkpoint_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            train_script = write_executable(
                root / "fake-train.py", "#!/usr/bin/env python3\n"
            )
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            runtime_path = result_dir / "runtime_config.json"
            write_complete_checkpoint_set(runtime_path, result_dir, 10)
            runtime_bytes = runtime_path.read_bytes()
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                DRY_RUN="1",
                RESUME="1",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--ckpt latest", result.stdout)
            self.assertEqual(runtime_path.read_bytes(), runtime_bytes)
            self.assertFalse(Path(f"{cache}.launcher.lock").exists())
            self.assertFalse(Path(f"{result_dir}.launcher.lock").exists())

            required = write_complete_checkpoint_set(runtime_path, result_dir, 20)
            (result_dir / "ckpts" / required[-1]).write_bytes(b"corrupt")
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                DRY_RUN="1",
                RESUME="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("checkpoint integrity", result.stderr.lower())
            self.assertEqual(runtime_path.read_bytes(), runtime_bytes)
            self.assertFalse(Path(f"{cache}.launcher.lock").exists())
            self.assertFalse(Path(f"{result_dir}.launcher.lock").exists())

    def test_resume_uses_custom_runtime_config_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            config_template = write_runtime_template(root, include_ema=True)
            train_log = root / "train.log"
            train_script = write_executable(
                root / "fake-train.py",
                "#!/usr/bin/env python3\n"
                "import os\n"
                "from pathlib import Path\n"
                "Path(os.environ['TRAIN_LOG']).write_text('\\n'.join(__import__('sys').argv[1:]), encoding='utf-8')\n",
            )
            result_dir = root / "results"
            runtime_path = result_dir / "custom_runtime.json"
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                RUNTIME_CONFIG=runtime_path,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(runtime_path.is_file())
            write_complete_checkpoint_set(runtime_path, result_dir, 10)
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                RUNTIME_CONFIG=runtime_path,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
                RESUME="1",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            train_args = train_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(train_args[train_args.index("--ckpt") + 1], "latest")
            self.assertEqual(train_args[train_args.index("--config") + 1], str(runtime_path.resolve()))
            before = runtime_path.read_bytes()
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                RUNTIME_CONFIG=runtime_path,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
                RESUME="1",
                LEARNING_RATE="0.0002",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("launcher fingerprint", result.stderr)
            self.assertEqual(runtime_path.read_bytes(), before)

    def test_resume_requires_matching_launcher_fingerprint_and_preserves_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            config_template = write_runtime_template(root, include_ema=True)
            train_script = write_executable(root / "fake-train.py", "#!/usr/bin/env python3\n")
            result_dir = root / "results"
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            runtime_path = result_dir / "runtime_config.json"
            write_complete_checkpoint_set(runtime_path, result_dir, 10)

            mismatches = {
                "enabled_stages": [256, 128, 64],
                "decoder_input_sha256": "a" * 64,
                "decoder_checkpoint_sha256": "b" * 64,
                "learning_rate": 0.0002,
            }
            for field, value in mismatches.items():
                with self.subTest(field=field):
                    existing = json.loads(runtime_path.read_text(encoding="utf-8"))
                    existing["launcher_fingerprint"][field] = value
                    runtime_path.write_text(json.dumps(existing), encoding="utf-8")
                    before = runtime_path.read_bytes()
                    result = run_wrapper_at(
                        root,
                        CACHE_DIR=cache,
                        CONFIG_TEMPLATE=config_template,
                        RESULT_DIR=result_dir,
                        TRAIN_SCRIPT=train_script,
                        RESUME="1",
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("launcher fingerprint", result.stderr)
                    self.assertEqual(runtime_path.read_bytes(), before)

    def test_resume_allows_max_steps_extension_with_same_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            config_template = write_runtime_template(root, include_ema=True)
            train_log = root / "train.log"
            train_script = write_executable(
                root / "fake-train.py",
                "#!/usr/bin/env python3\n"
                "import os\n"
                "from pathlib import Path\n"
                "Path(os.environ['TRAIN_LOG']).write_text(' '.join(__import__('sys').argv[1:]), encoding='utf-8')\n",
            )
            result_dir = root / "results"
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
                MAX_STEPS="20",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            runtime_path = result_dir / "runtime_config.json"
            write_complete_checkpoint_set(runtime_path, result_dir, 10)
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
                RESUME="1",
                MAX_STEPS="33",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--max_steps 33", train_log.read_text(encoding="utf-8"))

    def test_resume_requires_existing_well_formed_runtime_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            config_template = write_runtime_template(root, include_ema=True)
            train_script = write_executable(root / "fake-train.py", "#!/usr/bin/env python3\n")
            result_dir = root / "results"
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            runtime_path = result_dir / "runtime_config.json"
            write_complete_checkpoint_set(runtime_path, result_dir, 10)

            runtime_path.unlink()
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                RESUME="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("existing regular non-symlink runtime_config.json", result.stderr)

            runtime_path.write_text("[]", encoding="utf-8")
            before = runtime_path.read_bytes()
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=config_template,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                RESUME="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing or malformed", result.stderr)
            self.assertEqual(runtime_path.read_bytes(), before)

    def test_fresh_run_allows_existing_runtime_config_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            train_log = root / "train.log"
            train_script = write_executable(
                root / "fake-train.sh",
                '''#!/usr/bin/env python3
import os

with open(os.environ["TRAIN_LOG"], "w", encoding="utf-8") as stream:
    stream.write("invoked")
''',
            )
            result_dir = root / "results"
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            runtime_path = result_dir / "runtime_config.json"
            self.assertEqual(list(result_dir.iterdir()), [runtime_path])
            train_log.unlink()
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(train_log.is_file())
            self.assertEqual(list(result_dir.iterdir()), [runtime_path])

    def test_fresh_run_rejects_and_preserves_partial_result_artifacts(self) -> None:
        artifact_cases = (
            ("training log", Path("train.log")),
            ("sample", Path("samples") / "step000001.png"),
            ("unknown checkpoint", Path("ckpts") / "unrecognized-checkpoint.bin"),
        )
        for label, relative_path in artifact_cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                cache = root / "cache"
                write_valid_cache(cache)
                result_dir = root / "results"
                result_dir.mkdir()
                runtime_path = result_dir / "runtime_config.json"
                runtime_bytes = b"approved runtime bytes\n"
                runtime_path.write_bytes(runtime_bytes)
                artifact = result_dir / relative_path
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact_bytes = f"preserve {label}\n".encode("utf-8")
                artifact.write_bytes(artifact_bytes)
                invocation_log = root / "trainer-invoked"
                train_script = write_executable(
                    root / "fake-train.py",
                    "#!/usr/bin/env python3\n"
                    "import os\n"
                    "from pathlib import Path\n"
                    "Path(os.environ['INVOCATION_LOG']).write_text('invoked', encoding='utf-8')\n",
                )
                result = run_wrapper_at(
                    root,
                    CACHE_DIR=cache,
                    RESULT_DIR=result_dir,
                    TRAIN_SCRIPT=train_script,
                    INVOCATION_LOG=invocation_log,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("choose a new RESULT_DIR", result.stderr)
                self.assertIn("archive/remove the prior partial run", result.stderr)
                self.assertEqual(runtime_path.read_bytes(), runtime_bytes)
                self.assertEqual(artifact.read_bytes(), artifact_bytes)
                self.assertFalse(invocation_log.exists())
                self.assertFalse(Path(f"{result_dir}.launcher.lock").exists())

    def test_real_preflight_rejects_missing_or_malformed_verified_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_script = write_executable(root / "fake-train.sh", "#!/usr/bin/env bash\nexit 0\n")
            missing_cache = root / "missing"
            missing_cache.mkdir()
            result = run_wrapper_at(
                root, CACHE_DIR=missing_cache, RESULT_DIR=root / "missing-result",
                TRAIN_SCRIPT=train_script,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "requested decoder observation bundle metadata is missing: chunk_007",
                result.stderr,
            )
            malformed_cache = root / "malformed"
            malformed_cache.mkdir()
            (malformed_cache / "chunk_007.metadata.json").write_text("{}", encoding="utf-8")
            result = run_wrapper_at(
                root, CACHE_DIR=malformed_cache, RESULT_DIR=root / "malformed-result",
                TRAIN_SCRIPT=train_script,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("metadata is missing required fields", result.stderr)
            other_cache = root / "other"
            write_valid_cache(other_cache, "chunk_008")
            result = run_wrapper_at(
                root, CACHE_DIR=other_cache, RESULT_DIR=root / "other-result",
                TRAIN_SCRIPT=train_script,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("chunk_007", result.stderr)

    def test_real_preflight_loads_the_selected_dataset_item(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            with (cache / "chunk_007.decoder_input.pt").open("ab") as stream:
                stream.write(b"corrupted")
            train_log = root / "train.log"
            train_script = write_executable(
                root / "fake-train.sh",
                "#!/usr/bin/env python3\n"
                "import os\n"
                "from pathlib import Path\n"
                "Path(os.environ['TRAIN_LOG']).write_text('invoked', encoding='utf-8')\n",
            )
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=root / "results",
                TRAIN_SCRIPT=train_script,
                TRAIN_LOG=train_log,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("verified cache preflight failed", result.stderr)
            self.assertFalse(train_log.exists())

    def test_checkpoint_symlink_refusal_preserves_runtime_and_lock_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            result_dir.mkdir()
            runtime_path = result_dir / "runtime_config.json"
            original_runtime = b"original runtime bytes\n"
            runtime_path.write_bytes(original_runtime)
            checkpoint_dir = result_dir / "ckpts"
            checkpoint_dir.mkdir()
            target = root / "outside-checkpoint.pt"
            target.write_bytes(b"outside")
            (checkpoint_dir / "model_step0000010.pt").symlink_to(target)
            train_script = write_executable(root / "fake-train.py", "#!/usr/bin/env python3\n")
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                RESUME="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("symlink", result.stderr)
            self.assertEqual(runtime_path.read_bytes(), original_runtime)
            self.assertFalse(Path(f"{result_dir}.launcher.lock").exists())

    def test_train_failure_rolls_back_runtime_and_releases_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            result_dir.mkdir()
            runtime_path = result_dir / "runtime_config.json"
            original_runtime = b"preserve this runtime\n"
            runtime_path.write_bytes(original_runtime)
            train_script = write_executable(
                root / "failing-train.py",
                "#!/usr/bin/env python3\nimport sys\nsys.exit(19)\n",
            )
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(runtime_path.read_bytes(), original_runtime)
            self.assertFalse(Path(f"{result_dir}.launcher.lock").exists())
            self.assertEqual(list(result_dir.glob(".runtime_config.candidate.*")), [])

    def test_failed_rollback_preserves_backup_and_reports_manual_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            result_dir.mkdir()
            runtime_path = result_dir / "runtime_config.json"
            original_runtime = b"preserve this runtime\n"
            runtime_path.write_bytes(original_runtime)
            train_script = write_executable(
                root / "failing-train.py",
                "#!/usr/bin/env python3\nimport sys\nsys.exit(19)\n",
            )
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                A5000_WRAPPER_TEST_FAIL_ROLLBACK_RESTORE="1",
            )
            self.assertNotEqual(result.returncode, 0)
            backups = list(result_dir.glob(".runtime_config.backup.*"))
            self.assertEqual(len(backups), 1)
            self.assertIn(str(backups[0]), result.stderr)
            self.assertIn("manually restore", result.stderr)
            self.assertFalse(Path(f"{result_dir}.launcher.lock").exists())

    def test_same_result_dir_is_locked_until_training_finishes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            started = root / "started"
            train_script = write_executable(
                root / "slow-train.py",
                "#!/usr/bin/env python3\n"
                "import os\n"
                "import time\n"
                "from pathlib import Path\n"
                "Path(os.environ['STARTED']).write_text('started', encoding='utf-8')\n"
                "time.sleep(10)\n",
            )
            env = wrapper_env(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                TRAIN_SCRIPT=train_script,
                STARTED=started,
            )
            first = subprocess.Popen(
                ["bash", str(SCRIPT)],
                cwd=ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.addCleanup(stop_process, first)
            for _ in range(100):
                if (
                    Path(f"{result_dir}.launcher.lock/owner").exists()
                    and Path(f"{cache}.launcher.lock/owner").exists()
                ):
                    break
                time.sleep(0.05)
            self.assertTrue(Path(f"{result_dir}.launcher.lock/owner").exists())
            self.assertTrue(Path(f"{cache}.launcher.lock/owner").exists())
            second = subprocess.run(
                ["bash", str(SCRIPT)],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            first_stdout, first_stderr = first.communicate(timeout=20)
            self.assertEqual(first.returncode, 0, first_stderr or first_stdout)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("lock", second.stderr.lower())
            self.assertFalse(Path(f"{result_dir}.launcher.lock").exists())
            self.assertFalse(Path(f"{cache}.launcher.lock").exists())

    def test_cache_dir_is_locked_through_capture_and_build(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            started = root / "capture-started"
            launcher = write_executable(
                root / "slow-launcher.sh",
                "#!/usr/bin/env bash\n"
                "if [[ \"$1\" == capture ]]; then\n"
                "  printf started > \"$STARTED\"\n"
                "  sleep 10\n"
                "fi\n",
            )
            env = wrapper_env(
                root,
                MODE="cache",
                CACHE_DIR=cache,
                BASE_LAUNCHER=launcher,
                STARTED=started,
            )
            first = subprocess.Popen(
                ["bash", str(SCRIPT)],
                cwd=ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.addCleanup(stop_process, first)
            for _ in range(300):
                if started.exists() and Path(f"{cache}.launcher.lock/owner").exists():
                    break
                time.sleep(0.05)
            self.assertTrue(started.exists())
            self.assertTrue(Path(f"{cache}.launcher.lock/owner").exists())
            second = subprocess.run(
                ["bash", str(SCRIPT)],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            first_stdout, first_stderr = first.communicate(timeout=20)
            self.assertEqual(first.returncode, 0, first_stderr or first_stdout)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("cache launcher lock", second.stderr.lower())
            self.assertFalse(Path(f"{cache}.launcher.lock").exists())

    def test_training_cache_lock_blocks_a_cache_builder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            started = root / "train-started"
            train_script = write_executable(
                root / "slow-train.py",
                "#!/usr/bin/env python3\n"
                "import os, time\n"
                "from pathlib import Path\n"
                "Path(os.environ['STARTED']).write_text('started', encoding='utf-8')\n"
                "time.sleep(10)\n",
            )
            first = subprocess.Popen(
                ["bash", str(SCRIPT)],
                cwd=ROOT,
                env=wrapper_env(
                    root,
                    CACHE_DIR=cache,
                    RESULT_DIR=result_dir,
                    TRAIN_SCRIPT=train_script,
                    STARTED=started,
                ),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.addCleanup(stop_process, first)
            for _ in range(300):
                if started.exists() and Path(f"{cache}.launcher.lock/owner").exists():
                    break
                time.sleep(0.05)
            self.assertTrue(started.exists())
            cache_result = run_wrapper_at(
                root,
                MODE="cache",
                CACHE_DIR=cache,
                BASE_LAUNCHER=write_executable(
                    root / "cache-launcher.sh", "#!/usr/bin/env bash\nexit 0\n"
                ),
            )
            first_stdout, first_stderr = first.communicate(timeout=20)
            self.assertEqual(first.returncode, 0, first_stderr or first_stdout)
            self.assertNotEqual(cache_result.returncode, 0)
            self.assertIn("cache launcher lock", cache_result.stderr.lower())

    def test_symlink_ancestors_are_rejected_for_wrapper_paths_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            metadata_path, checkpoint, decoder_config = write_valid_cache(cache)
            real_parent = root / "real-parent"
            real_parent.mkdir()
            (real_parent / "template.json").write_bytes(CONFIG.read_bytes())
            ancestor = root / "ancestor-link"
            ancestor.symlink_to(real_parent, target_is_directory=True)
            train_script = write_executable(root / "fake-train.py", "#!/usr/bin/env python3\n")
            for overrides in (
                {"RESULT_DIR": ancestor / "results"},
                {"RUNTIME_CONFIG": ancestor / "runtime.json"},
                {"CONFIG_TEMPLATE": ancestor / "template.json"},
            ):
                with self.subTest(overrides=overrides):
                    result = run_wrapper_at(
                        root,
                        CACHE_DIR=cache,
                        TRAIN_SCRIPT=train_script,
                        **overrides,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("symlink", result.stderr)
            external_link = root / "external-link"
            external_link.symlink_to(cache, target_is_directory=True)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["decoder_checkpoint_path"] = str(external_link / checkpoint.name)
            metadata["decoder_config_path"] = str(external_link / decoder_config.name)
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            result = run_wrapper(
                DATA_ROOT=root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=CONFIG,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("symlink", result.stderr)

    def test_external_runtime_parent_is_rejected_before_artifacts_or_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            external_runtime = root / "external" / "custom_runtime.json"
            train_script = write_executable(root / "fake-train.py", "#!/usr/bin/env python3\n")
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                RUNTIME_CONFIG=external_runtime,
                TRAIN_SCRIPT=train_script,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("direct child of RESULT_DIR", result.stderr)
            self.assertFalse(result_dir.exists())
            self.assertFalse(Path(f"{result_dir}.launcher.lock").exists())
            self.assertFalse(external_runtime.parent.exists())

    def test_failed_publication_preserves_existing_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            result_dir.mkdir()
            runtime_path = result_dir / "custom_runtime.json"
            original_runtime = b"existing runtime bytes\n"
            runtime_path.write_bytes(original_runtime)
            train_script = write_executable(root / "fake-train.py", "#!/usr/bin/env python3\n")
            result = run_wrapper_at(
                root,
                CACHE_DIR=cache,
                RESULT_DIR=result_dir,
                RUNTIME_CONFIG=runtime_path,
                TRAIN_SCRIPT=train_script,
                A5000_WRAPPER_TEST_FAIL_PUBLICATION="1",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("publication", result.stderr)
            self.assertEqual(runtime_path.read_bytes(), original_runtime)
            self.assertFalse(Path(f"{result_dir}.launcher.lock").exists())
            self.assertEqual(list(result_dir.glob(".runtime_config.*")), [])

    def test_relative_overrides_normalize_from_code_root_for_env_and_training_argv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result_dir = root / "results"
            runtime_path = result_dir / "custom_runtime.json"
            train_log = root / "train.log"
            train_script = write_executable(
                root / "fake-train.py",
                "#!/usr/bin/env python3\n"
                "import os\n"
                "from pathlib import Path\n"
                "Path(os.environ['TRAIN_LOG']).write_text('\\n'.join(__import__('sys').argv[1:]), encoding='utf-8')\n",
            )
            relative = lambda path: os.path.relpath(path, ROOT)
            result = run_wrapper_at(
                root,
                DATA_ROOT=relative(root),
                CACHE_DIR=relative(cache),
                CONFIG_TEMPLATE=relative(CONFIG),
                RESULT_DIR=relative(result_dir),
                RUNTIME_CONFIG=relative(runtime_path),
                TRAIN_SCRIPT=relative(train_script),
                PYTHON=relative(Path(os.path.realpath(sys.executable))),
                TRAIN_LOG=train_log,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            normalized = runtime_path.resolve()
            train_args = train_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(train_args[train_args.index("--config") + 1], str(normalized))
            self.assertEqual(train_args[train_args.index("--output_dir") + 1], str(result_dir.resolve()))
            self.assertEqual(train_args[train_args.index("--load_dir") + 1], str(result_dir.resolve()))
            self.assertEqual(train_args[train_args.index("--data_dir") + 1], str(cache.resolve()))
            self.assertIn(str(normalized), result.stdout)

    def test_relative_path_through_symlink_is_rejected_before_normalization(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            link = root / "link"
            link.symlink_to(target, target_is_directory=True)
            relative_result = os.path.relpath(link / "results", ROOT)
            result = run_wrapper(DATA_ROOT=root, RESULT_DIR=relative_result)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("symlink", result.stderr)

    def test_final_python_symlink_resolves_for_delegated_child(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            python_target = Path(os.path.realpath(sys.executable))
            python_link = root / "python"
            python_link.symlink_to(python_target)
            launch_log = root / "launcher.log"
            launcher = write_executable(
                root / "fake-launcher.sh",
                "#!/usr/bin/env bash\nprintf '%s\\n' \"$PYTHON\" >> \"$LAUNCH_LOG\"\n",
            )
            result = run_wrapper_at(
                root,
                MODE="cache",
                BASE_LAUNCHER=launcher,
                PYTHON=python_link,
                LAUNCH_LOG=launch_log,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                launch_log.read_text(encoding="utf-8").splitlines(),
                [str(python_target), str(python_target)],
            )

    def test_python_path_rejects_symlinked_parent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real_parent = root / "real-parent"
            real_parent.mkdir()
            python_target = write_executable(real_parent / "python", "#!/usr/bin/env bash\n")
            linked_parent = root / "linked-parent"
            linked_parent.symlink_to(real_parent, target_is_directory=True)
            result = run_wrapper(DATA_ROOT=root, PYTHON=linked_parent / python_target.name)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("symlink", result.stderr)

    def test_python_path_rejects_missing_and_nonexecutable_targets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing_target = root / "missing-python"
            nonexecutable_target = root / "nonexecutable-python"
            nonexecutable_target.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            dangling_link = root / "dangling-python"
            dangling_link.symlink_to(missing_target)
            for python_path in (missing_target, nonexecutable_target, dangling_link):
                with self.subTest(python_path=python_path):
                    result = run_wrapper(DATA_ROOT=root, PYTHON=python_path)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("regular executable file", result.stderr)

    def test_bare_python_command_is_accepted_in_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as data_root:
            result = run_wrapper(DATA_ROOT=data_root, PYTHON="python3")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(" python3 ", result.stdout)
            self.assertEqual(list(Path(data_root).iterdir()), [])

    def test_dry_run_does_not_create_a_launcher_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_dir = root / "results"
            result = run_wrapper(DATA_ROOT=root, RESULT_DIR=result_dir)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(Path(f"{result_dir}.launcher.lock").exists())
            cache_dir = root / "output/2F-DT-part01_zup/observation_texture_decoder_cache"
            self.assertFalse(Path(f"{cache_dir}.launcher.lock").exists())

    def test_subprocess_failures_are_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            failing_launcher = write_executable(root / "fail-launcher.sh", "#!/usr/bin/env bash\nexit 17\n")
            result = run_wrapper_at(root, MODE="cache", BASE_LAUNCHER=failing_launcher)
            self.assertNotEqual(result.returncode, 0)
            cache = root / "cache"
            write_valid_cache(cache)
            failing_train = write_executable(root / "fail-train.sh", "#!/usr/bin/env bash\nexit 19\n")
            result = run_wrapper_at(root, CACHE_DIR=cache, TRAIN_SCRIPT=failing_train)
            self.assertNotEqual(result.returncode, 0)

    def test_dry_run_accepts_all_supported_stage_modes(self) -> None:
        for stages in ("64", "128,64", "256,128,64"):
            with self.subTest(stages=stages):
                result = run_wrapper(STAGES=stages)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("mode=train", result.stdout)
                self.assertIn(f"stages={stages}", result.stdout)
                self.assertIn("steps=20", result.stdout)
                self.assertIn("lr=0.0001", result.stdout)
                self.assertIn("resume=0", result.stdout)
                self.assertIn("gpu=0", result.stdout)
                self.assertIn("part=chunk_007", result.stdout)
                self.assertIn("[dry-run]", result.stdout)
                if stages == "64":
                    self.assertNotIn("24 GB", result.stderr)
                else:
                    self.assertIn("24 GB", result.stderr)

    def test_invalid_enum_and_numeric_values_fail(self) -> None:
        invalid_values = (
            {"MODE": "invalid"},
            {"STAGES": "64,128"},
            {"MAX_STEPS": "0"},
            {"LEARNING_RATE": "nan"},
            {"LEARNING_RATE": "inf"},
            {"LEARNING_RATE": "0"},
            {"LEARNING_RATE": "-0.1"},
            {"LEARNING_RATE": "1..2"},
            {"LEARNING_RATE": "1e"},
            {"LEARNING_RATE": "1e309"},
            {"RESUME": "2"},
            {"DRY_RUN": "2"},
            {"SAMPLE_INTERVAL": "0"},
            {"SAVE_INTERVAL": "-1"},
            {"SAMPLE_INTERVAL": "not-an-integer"},
            {"SAVE_INTERVAL": "1.5"},
        )
        for overrides in invalid_values:
            with self.subTest(overrides=overrides):
                result = run_wrapper(**overrides)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Traceback", result.stderr)

    def test_learning_rate_accepts_decimal_and_scientific_notation(self) -> None:
        for learning_rate in ("0.0001", "1e-4", ".25", "+5.0e-5"):
            with self.subTest(learning_rate=learning_rate):
                result = run_wrapper(LEARNING_RATE=learning_rate)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_run_wrapper_strips_contaminated_controlled_environment(self) -> None:
        contaminated = {
            "MODE": "cache",
            "STAGES": "256,128,64",
            "MAX_STEPS": "99",
            "LEARNING_RATE": "0.2",
            "RESUME": "1",
            "GPU_ID": "99",
            "SAMPLE_INTERVAL": "7",
            "SAVE_INTERVAL": "8",
            "DRY_RUN": "0",
            "PART_NAME": "polluted",
            "PYTHON": "/missing/python",
            "DATA_ROOT": "/polluted/data-root",
            "CACHE_DIR": "/polluted/cache",
            "RESULT_DIR": "/polluted/results",
            "TRAIN_SCRIPT": "/polluted/train.py",
        }
        with patch.dict(os.environ, contaminated, clear=False):
            result = run_wrapper()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("mode=train", result.stdout)
        self.assertIn("stages=64", result.stdout)
        self.assertIn("steps=20", result.stdout)
        self.assertIn("lr=0.0001", result.stdout)
        self.assertIn("resume=0", result.stdout)
        self.assertIn("gpu=0", result.stdout)
        self.assertIn("part=chunk_007", result.stdout)

    def test_run_wrapper_does_not_execute_hostile_bash_env(self) -> None:
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as data_root:
            marker = Path(root) / "bash-env-was-executed"
            bash_env = Path(root) / "hostile.bashenv"
            bash_env.write_text(
                "printf executed > \"%s\"\n" % marker,
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"BASH_ENV": str(bash_env)}, clear=False):
                result = run_wrapper(DATA_ROOT=data_root)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(marker.exists())

    def test_dry_run_never_invokes_python_or_writes_data_root(self) -> None:
        with tempfile.TemporaryDirectory() as sentinel_root, tempfile.TemporaryDirectory() as data_root:
            marker = Path(sentinel_root) / "python-was-invoked"
            sentinel = Path(sentinel_root) / "python-sentinel.sh"
            sentinel.write_text(
                "#!/usr/bin/env bash\nprintf invoked > \"%s\"\nexit 99\n" % marker,
                encoding="utf-8",
            )
            sentinel.chmod(0o755)
            result = run_wrapper(PYTHON=sentinel, DATA_ROOT=data_root)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(marker.exists())
            self.assertEqual(list(Path(data_root).iterdir()), [])

    def test_gpu_id_and_part_name_reject_invalid_or_injected_values(self) -> None:
        for gpu_id in ("-1", "1.5", "gpu", "1\n2"):
            with self.subTest(gpu_id=gpu_id):
                result = run_wrapper(GPU_ID=gpu_id)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("INJECTED=1", result.stdout + result.stderr)
        for part_name in ("-chunk", "bad/name", "chunk_1", "chunk_0000", "bad\nINJECTED=1"):
            with self.subTest(part_name=part_name):
                result = run_wrapper(PART_NAME=part_name)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("INJECTED=1", result.stdout + result.stderr)

    def test_dry_run_writes_no_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as data_root:
            result = run_wrapper(DATA_ROOT=data_root)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(list(Path(data_root).iterdir()), [])

    def test_dry_run_rejects_consumer_invalid_metadata_without_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            metadata_path, _, _ = write_valid_cache(cache)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["schema_version"] = metadata["schema_version"] + 1
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            result = run_wrapper(
                DATA_ROOT=root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=CONFIG,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("schema version", result.stderr)
            self.assertEqual(list(root.iterdir()), [cache])

    def test_dry_run_validates_manifest_without_loading_payload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            write_valid_cache(cache)
            result = run_wrapper(
                DATA_ROOT=root,
                CACHE_DIR=cache,
                CONFIG_TEMPLATE=CONFIG,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("[dry-run] manifest-only cache validation", result.stdout)
            self.assertEqual(list(root.iterdir()), [cache])

    def test_a5000_template_uses_real_decoder_and_safe_training_defaults(self) -> None:
        with CONFIG.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
        with CANONICAL_DECODER_CONFIG.open("r", encoding="utf-8") as stream:
            canonical_config = json.load(stream)

        model = config["models"]["model"]
        dataset = config["dataset"]
        trainer = config["trainer"]
        model_args = model["args"]
        expected_decoder_args = copy.deepcopy(
            canonical_config["models"]["model"]["args"]["decoder_args"]
        )
        expected_decoder_args["block_args"] = [{}, {}, {}, {}, {}]
        self.assertEqual(model["name"], "ObservationInjectedTextureDecoder")
        self.assertEqual(dataset["name"], "ObservationTextureDecoderCacheDataset")
        self.assertEqual(trainer["name"], "ObservationTextureDecoderTrainer")
        self.assertEqual(
            model_args["decoder_args"],
            expected_decoder_args,
        )
        self.assertEqual(
            model_args["decoder_args"]["block_args"],
            [{}, {}, {}, {}, {}],
        )
        self.assertEqual(model_args["enabled_stages"], [64])
        self.assertIsNone(model_args["decoder_checkpoint"])

        trainer_args = trainer["args"]
        self.assertIsNone(trainer_args["mix_precision_mode"])
        self.assertNotIn("fp16_mode", trainer_args)
        self.assertEqual(trainer_args["num_workers_per_gpu"], 1)
        self.assertEqual(trainer_args["batch_size_per_gpu"], 1)
        self.assertEqual(trainer_args["batch_split"], 1)
        self.assertEqual(trainer_args["max_steps"], 200)
        self.assertEqual(trainer_args["optimizer"]["args"]["lr"], 1e-4)
        self.assertEqual(trainer_args["i_sample"], 50)
        self.assertEqual(trainer_args["i_save"], 200)


if __name__ == "__main__":
    unittest.main()
