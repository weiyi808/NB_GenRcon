"""全场景区域一致纹理烘焙、断点续跑与多材质 GLB 合并。"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Callable, Sequence, TextIO

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.texture import TextureVisuals

try:
    from nb_code.texture_projection.atlas_baker import (
        _clone_material_with_atlas,
        _fsync_directory,
        _snapshot_material_contract,
        _validate_float_roundtrip,
        _validate_material,
    )
    from nb_code.project_texture import _build_bake_input_summary
    from nb_code.texture_projection.cameras import load_camera_bundle
    from nb_code.texture_projection.glb_io import load_glb_scene
except ModuleNotFoundError:
    from texture_projection.atlas_baker import (
        _clone_material_with_atlas,
        _fsync_directory,
        _snapshot_material_contract,
        _validate_float_roundtrip,
        _validate_material,
    )
    from project_texture import _build_bake_input_summary
    from texture_projection.cameras import load_camera_bundle
    from texture_projection.glb_io import load_glb_scene


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE_DIR = Path(
    "/media/b/workspace/projects/vision/GenRecon/output/2F-DT-part01_zup"
)
DEFAULT_PYTHON = Path(
    "/media/b/E28291088290E279/condadata/envs/genrecon/bin/python"
)
COMPLETION_MARKER = ".full_scene_complete.json"


@dataclass(frozen=True)
class FullSceneConfig:
    scene_dir: Path
    output_dir: Path
    python: Path
    visibility_size: int = 1024
    atlas_size: int = 4096
    padding_pixels: int = 4
    gutter_padding_pixels: int = 16
    sample_chunk: int = 1_000_000
    region_max_normal_angle: float = 20.0
    region_min_camera_coverage: float = 0.60
    near: float = 0.01
    far: float = 1000.0
    device: str = "cuda"
    mode: str = "resume"
    dry_run: bool = False
    connect_uv_seams: bool = False
    recover_subpixel_faces: bool = False
    subpixel_depth_rtol: float = 1e-5
    flat_surface_score_floor: float = 0.


@dataclass(frozen=True)
class ChunkValidation:
    valid: bool
    reason: str
    report: dict[str, object] | None = None


@dataclass(frozen=True)
class MergeResult:
    path: Path
    chunk_names: tuple[str, ...]
    geometry_count: int
    vertex_count: int
    face_count: int
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class _MergeExpectation:
    part: object
    atlas_rgba: np.ndarray
    material_snapshot: object


class RunLogger:
    def __init__(self, path: Path, stream: TextIO) -> None:
        self.path = Path(path)
        self.stream = stream
        self._file: TextIO | None = None

    def __enter__(self) -> "RunLogger":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8")
        return self

    def __exit__(self, *args: object) -> None:
        if self._file is not None:
            self._file.flush()
            os.fsync(self._file.fileno())
            self._file.close()
            self._file = None

    def write(self, message: str) -> None:
        line = message if message.endswith("\n") else message + "\n"
        self.stream.write(line)
        self.stream.flush()
        if self._file is None:
            raise RuntimeError("RunLogger must be used as a context manager")
        self._file.write(line)
        self._file.flush()


class OutputRunLock:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._stream: TextIO | None = None

    def __enter__(self) -> "OutputRunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            stream.close()
            raise RuntimeError(
                f"another full-scene run is already active: {self.path}"
            ) from exc
        stream.seek(0)
        stream.truncate()
        stream.write(f"pid={os.getpid()}\n")
        stream.flush()
        self._stream = stream
        return self

    def __exit__(self, *args: object) -> None:
        if self._stream is not None:
            fcntl.flock(self._stream.fileno(), fcntl.LOCK_UN)
            self._stream.close()
            self._stream = None


def discover_chunk_names(path: Path) -> tuple[str, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    chunks = payload.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError(
            "chunk_transforms.json chunks must be a nonempty list"
        )

    indices: list[int] = []
    for item in chunks:
        if not isinstance(item, dict):
            raise ValueError("each chunk must be an object")
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("chunk index must be an integer")
        if index < 0:
            raise ValueError("chunk index must be nonnegative")
        indices.append(index)
    if len(indices) != len(set(indices)):
        raise ValueError("chunk indices must not contain duplicates")
    return tuple(f"chunk_{index:03d}" for index in sorted(indices))


def sort_chunk_names(chunk_names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(chunk_names, (str, bytes)):
        raise ValueError("chunk_names must be a sequence")
    indexed = []
    for name in chunk_names:
        if not isinstance(name, str):
            raise ValueError("chunk name must be a string")
        match = re.fullmatch(r"chunk_(\d{3,})", name)
        if match is None:
            raise ValueError(f"invalid chunk name: {name!r}")
        indexed.append((int(match.group(1)), name))
    if not indexed or len({name for _, name in indexed}) != len(indexed):
        raise ValueError("chunk_names must be nonempty and unique")
    if len({index for index, _ in indexed}) != len(indexed):
        raise ValueError("chunk names must identify unique numeric indices")
    return tuple(name for _, name in sorted(indexed))


def expected_chunk_artifacts(chunk_name: str) -> dict[str, str]:
    return {
        "atlas": f"{chunk_name}_best_view_atlas.png",
        "source_camera": f"{chunk_name}_source_camera.png",
        "gutter_fill": f"{chunk_name}_gutter_fill.png",
        "textured_glb": f"{chunk_name}_best_view_textured.glb",
        "report": f"{chunk_name}_bake_report.json",
        "region_ids": f"{chunk_name}_region_ids.png",
        "region_camera": f"{chunk_name}_region_camera.png",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="01 - 全场景区域一致纹理烘焙与合并",
        formatter_class=lambda prog: argparse.ArgumentDefaultsHelpFormatter(
            prog, width=120
        ),
    )
    parser.add_argument("--scene-dir", type=Path, default=DEFAULT_SCENE_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--resume",
        dest="mode",
        action="store_const",
        const="resume",
        help="复用参数及输入完全匹配且验证通过的 chunk",
    )
    modes.add_argument(
        "--force",
        dest="mode",
        action="store_const",
        const="force",
        help="忽略已有结果并重新处理全部 chunk",
    )
    parser.set_defaults(mode="resume")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅显示 chunk 和命令，不创建文件",
    )
    parser.add_argument("--visibility-size", type=int, default=1024)
    parser.add_argument("--atlas-size", type=int, default=4096)
    parser.add_argument("--padding-pixels", type=int, default=4)
    parser.add_argument("--gutter-padding-pixels", type=int, default=16)
    parser.add_argument("--sample-chunk", type=int, default=1_000_000)
    parser.add_argument("--region-max-normal-angle", type=float, default=20.0)
    parser.add_argument("--connect-uv-seams", action="store_true")
    parser.add_argument("--recover-subpixel-faces", action="store_true")
    parser.add_argument("--subpixel-depth-rtol", type=float, default=1e-5)
    parser.add_argument("--flat-surface-score-floor", type=float, default=0.)
    parser.add_argument(
        "--region-min-camera-coverage", type=float, default=0.60
    )
    parser.add_argument("--near", type=float, default=0.01)
    parser.add_argument("--far", type=float, default=1000.0)
    parser.add_argument("--device", default="cuda")
    return parser


def _positive_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def config_from_arguments(arguments: argparse.Namespace) -> FullSceneConfig:
    if not np.isfinite(arguments.flat_surface_score_floor) or not 0. <= arguments.flat_surface_score_floor <= 1.:
        raise ValueError("flat surface score floor must be in [0,1]")
    if not np.isfinite(arguments.subpixel_depth_rtol) or not 1e-6 <= arguments.subpixel_depth_rtol <= 1e-4:
        raise ValueError("subpixel depth tolerance must be in [1e-6, 1e-4]")
    visibility_size = _positive_integer(
        "visibility_size", arguments.visibility_size
    )
    atlas_size = _positive_integer("atlas_size", arguments.atlas_size)
    sample_chunk = _positive_integer("sample_chunk", arguments.sample_chunk)
    padding_pixels = arguments.padding_pixels
    if (
        isinstance(padding_pixels, bool)
        or not isinstance(padding_pixels, int)
        or padding_pixels < 0
    ):
        raise ValueError("padding_pixels must be a nonnegative integer")
    gutter_padding_pixels = arguments.gutter_padding_pixels
    if (
        isinstance(gutter_padding_pixels, bool)
        or not isinstance(gutter_padding_pixels, int)
        or gutter_padding_pixels < 0
    ):
        raise ValueError(
            "gutter_padding_pixels must be a nonnegative integer"
        )

    angle = float(arguments.region_max_normal_angle)
    if not math.isfinite(angle) or not 0.0 <= angle <= 180.0:
        raise ValueError("normal angle must be finite and in [0, 180]")
    coverage = float(arguments.region_min_camera_coverage)
    if not math.isfinite(coverage) or not 0.0 <= coverage <= 1.0:
        raise ValueError("camera coverage must be finite and in [0, 1]")
    near = float(arguments.near)
    far = float(arguments.far)
    if not math.isfinite(near) or not math.isfinite(far) or not 0 < near < far:
        raise ValueError("near and far must be finite and satisfy 0 < near < far")

    scene_dir = Path(arguments.scene_dir)
    output_dir = (
        Path(arguments.output_dir)
        if arguments.output_dir is not None
        else scene_dir / "texture_projection_uv_regions_all"
    )
    return FullSceneConfig(
        scene_dir=scene_dir,
        output_dir=output_dir,
        python=Path(arguments.python),
        visibility_size=visibility_size,
        atlas_size=atlas_size,
        padding_pixels=padding_pixels,
        gutter_padding_pixels=gutter_padding_pixels,
        sample_chunk=sample_chunk,
        region_max_normal_angle=angle,
        region_min_camera_coverage=coverage,
        near=near,
        far=far,
        device=str(arguments.device),
        mode=str(arguments.mode),
        dry_run=bool(arguments.dry_run),
        connect_uv_seams=bool(arguments.connect_uv_seams),
        recover_subpixel_faces=bool(arguments.recover_subpixel_faces),
        subpixel_depth_rtol=arguments.subpixel_depth_rtol,
        flat_surface_score_floor=arguments.flat_surface_score_floor,
    )


def build_bake_command(
    config: FullSceneConfig, chunk_name: str
) -> tuple[str, ...]:
    return (
        str(config.python),
        str(REPOSITORY_ROOT / "nb_code" / "project_texture.py"),
        "bake-region-view",
        "--scene-dir",
        str(config.scene_dir),
        "--output-dir",
        str(config.output_dir / "chunks" / chunk_name),
        "--part-name",
        chunk_name,
        "--scene-frame",
        "glb-zup",
        "--visibility-size",
        str(config.visibility_size),
        "--atlas-size",
        str(config.atlas_size),
        "--padding-pixels",
        str(config.padding_pixels),
        "--gutter-padding-pixels",
        str(config.gutter_padding_pixels),
        "--sample-chunk",
        str(config.sample_chunk),
        "--near",
        str(config.near),
        "--far",
        str(config.far),
        "--region-max-normal-angle",
        str(config.region_max_normal_angle),
        "--region-min-camera-coverage",
        str(config.region_min_camera_coverage),
        "--device",
        config.device,
    ) + (("--connect-uv-seams",) if config.connect_uv_seams else ()) + (
        ("--recover-subpixel-faces",) if config.recover_subpixel_faces else ()
    ) + (
        ("--subpixel-depth-rtol", str(config.subpixel_depth_rtol))
        if config.recover_subpixel_faces else ()
    ) + (
        ("--flat-surface-score-floor", str(config.flat_surface_score_floor))
        if config.flat_surface_score_floor else ()
    )


def _validate_core_inputs(config: FullSceneConfig) -> None:
    for name in ("scene.glb", "cameras.json", "chunk_transforms.json"):
        path = config.scene_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)


def validate_scene_chunk_names(
    config: FullSceneConfig, chunk_names: Sequence[str]
) -> None:
    loaded = load_glb_scene(config.scene_dir / "scene.glb")
    counts = Counter(part.name for part in loaded.parts)
    for chunk_name in chunk_names:
        count = counts.get(chunk_name, 0)
        if count != 1:
            raise ValueError(
                f"scene.glb must contain {chunk_name} exactly once, found {count}"
            )


def build_current_input_summary(config: FullSceneConfig) -> dict[str, object]:
    cameras_path = config.scene_dir / "cameras.json"
    transforms_path = config.scene_dir / "chunk_transforms.json"
    bundle = load_camera_bundle(cameras_path, transforms_path)
    return _build_bake_input_summary(
        config.scene_dir / "scene.glb",
        cameras_path,
        transforms_path,
        bundle.cameras,
    )


def _require_finite_json(value: object, path: str = "report") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _require_finite_json(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _require_finite_json(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must contain only finite numbers")


def _validate_report_contract(
    config: FullSceneConfig,
    chunk_name: str,
    report: dict[str, object],
    current_inputs: dict[str, object],
) -> None:
    artifacts = expected_chunk_artifacts(chunk_name)
    expected_outputs = {
        key: artifacts[key]
        for key in (
            "atlas",
            "source_camera",
            "gutter_fill",
            "textured_glb",
            "report",
        )
    }
    expected_diagnostics = {
        key: artifacts[key] for key in ("region_ids", "region_camera")
    }
    exact_values = {
        "assignment_mode": "region",
        "requested_part_name": chunk_name,
        "scene_frame": "glb-zup",
        "visibility_size": config.visibility_size,
        "atlas_size": config.atlas_size,
        "padding_pixels": config.padding_pixels,
        "gutter_padding_pixels": config.gutter_padding_pixels,
        "sample_chunk": config.sample_chunk,
        "near": config.near,
        "far": config.far,
    }
    for key, expected in exact_values.items():
        if report.get(key) != expected:
            raise ValueError(
                f"report {key} mismatch: expected {expected!r}, "
                f"got {report.get(key)!r}"
            )
    reported_device = report.get("device")
    device_matches = reported_device == config.device
    if config.device == "cuda" and isinstance(reported_device, str):
        device_matches = reported_device == "cuda" or reported_device.startswith(
            "cuda:"
        )
    if not device_matches:
        raise ValueError(
            f"report device mismatch: expected {config.device!r}, "
            f"got {reported_device!r}"
        )
    if report.get("outputs") != expected_outputs:
        raise ValueError("report outputs do not match expected artifact names")
    if report.get("standalone_diagnostics") != expected_diagnostics:
        raise ValueError(
            "report standalone diagnostics do not match expected artifact names"
        )
    region = report.get("region_selection")
    if not isinstance(region, dict):
        raise ValueError("report region_selection must be an object")
    if region.get("max_normal_angle_degrees") != (
        config.region_max_normal_angle
    ):
        raise ValueError("report region normal angle mismatch")
    if region.get("min_camera_coverage") != (
        config.region_min_camera_coverage
    ):
        raise ValueError("report region camera coverage mismatch")
    if region.get("connect_uv_seams", False) != config.connect_uv_seams:
        raise ValueError("report region UV seam topology mismatch")
    if region.get("recover_subpixel_faces", False) != config.recover_subpixel_faces:
        raise ValueError("report subpixel visibility mismatch")
    if config.recover_subpixel_faces and region.get("subpixel_depth_rtol", 1e-5) != config.subpixel_depth_rtol:
        raise ValueError("report subpixel depth tolerance mismatch")
    if region.get("flat_surface_score_floor", 0.) != config.flat_surface_score_floor:
        raise ValueError("report flat surface score floor mismatch")
    if report.get("inputs") != current_inputs:
        raise ValueError("report input manifest does not match current inputs")
    required_mappings = (
        "selected",
        "observed_faces",
        "atlas_covered_texels",
        "covered_texel_provenance",
        "region_selection",
        "projected_camera_switches",
        "gutter_filled",
    )
    for key in required_mappings:
        if not isinstance(report.get(key), dict):
            raise ValueError(f"report {key} must be an object")
    for key in ("vertex_count", "face_count"):
        value = report["selected"].get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"report selected.{key} must be positive")
    for key in ("observed_faces", "atlas_covered_texels"):
        count = report[key].get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"report {key}.count must be nonnegative")
    gutter_count = report["gutter_filled"].get("count")
    if (
        isinstance(gutter_count, bool)
        or not isinstance(gutter_count, int)
        or gutter_count < 0
    ):
        raise ValueError("report gutter_filled.count must be nonnegative")
    provenance = report["covered_texel_provenance"]
    for key in (
        "direct_projected",
        "padding_filled",
        "unchanged_original_fallback",
    ):
        item = provenance.get(key)
        if not isinstance(item, dict):
            raise ValueError(f"report provenance {key} must be an object")
        count = item.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"report provenance {key}.count must be nonnegative")
    for key in (
        "region_count",
        "selected_region_count",
        "rejected_region_count",
    ):
        value = region.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"report region_selection.{key} must be nonnegative")
    switches = report["projected_camera_switches"]
    for orientation in ("horizontal", "vertical"):
        item = switches.get(orientation)
        if not isinstance(item, dict) or not isinstance(
            item.get("rate"), (int, float)
        ):
            raise ValueError(
                f"report projected_camera_switches.{orientation}.rate "
                "must be numeric"
            )
    runtime = report.get("prepublication_seconds")
    if not isinstance(runtime, (int, float)) or isinstance(runtime, bool):
        raise ValueError("report prepublication_seconds must be numeric")


def _validate_chunk_pngs(
    config: FullSceneConfig,
    chunk_dir: Path,
    artifacts: dict[str, str],
    report: dict[str, object],
) -> None:
    for key in (
        "atlas",
        "source_camera",
        "gutter_fill",
        "region_ids",
        "region_camera",
    ):
        path = chunk_dir / artifacts[key]
        try:
            with Image.open(path) as image:
                image.load()
                if image.mode != "RGBA":
                    raise ValueError(
                        f"{path.name} PNG mode must be RGBA, got {image.mode}"
                    )
                if image.size != (config.atlas_size, config.atlas_size):
                    raise ValueError(
                        f"{path.name} PNG size must be "
                        f"{config.atlas_size} x {config.atlas_size}"
                    )
                if key == "gutter_fill":
                    pixels = np.asarray(image, dtype=np.uint8)
                    empty = np.all(pixels == 0, axis=2)
                    filled = np.all(pixels == 255, axis=2)
                    if not np.all(empty | filled):
                        raise ValueError(
                            f"{path.name} must be a binary RGBA mask"
                        )
                    actual_count = int(np.count_nonzero(filled))
                    reported_count = int(report["gutter_filled"]["count"])
                    if actual_count != reported_count:
                        raise ValueError(
                            f"{path.name} gutter fill count mismatch: "
                            f"report={reported_count}, PNG={actual_count}"
                        )
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"{path.name} PNG cannot be decoded: {exc}") from exc


def _validate_chunk_glb(
    chunk_dir: Path,
    artifacts: dict[str, str],
    chunk_name: str,
    report: dict[str, object],
) -> None:
    loaded = load_glb_scene(chunk_dir / artifacts["textured_glb"])
    if len(loaded.parts) != 1:
        raise ValueError("textured GLB must contain exactly one part")
    part = loaded.parts[0]
    if part.name != chunk_name:
        raise ValueError(
            f"textured GLB part name mismatch: {part.name!r} != {chunk_name!r}"
        )
    selected = report.get("selected")
    if not isinstance(selected, dict):
        raise ValueError("report selected must be an object")
    if (
        len(part.vertices_world) != selected.get("vertex_count")
        or len(part.faces) != selected.get("face_count")
    ):
        raise ValueError("textured GLB geometry count does not match report")
    with Image.open(chunk_dir / artifacts["atlas"]) as atlas_image:
        atlas_rgba = np.asarray(atlas_image.convert("RGBA"))
    embedded_rgba = np.asarray(part.base_color.convert("RGBA"))
    if (
        embedded_rgba.shape != atlas_rgba.shape
        or not np.array_equal(embedded_rgba, atlas_rgba)
    ):
        raise ValueError(
            "textured GLB embedded base-color does not match atlas PNG"
        )


def _validate_resumable_chunk(
    config: FullSceneConfig,
    chunk_name: str,
    current_inputs: dict[str, object] | None,
) -> dict[str, object]:
    artifacts = expected_chunk_artifacts(chunk_name)
    chunk_dir = config.output_dir / "chunks" / chunk_name
    for filename in artifacts.values():
        path = chunk_dir / filename
        if not path.is_file():
            raise ValueError(f"missing regular artifact: {path}")
    if current_inputs is None:
        current_inputs = build_current_input_summary(config)
    _validate_completion_marker(
        config, chunk_name, chunk_dir, artifacts, current_inputs
    )

    report_path = chunk_dir / artifacts["report"]
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"report JSON cannot be decoded: {exc}") from exc
    if not isinstance(report, dict):
        raise ValueError("report JSON root must be an object")
    _require_finite_json(report)
    _validate_report_contract(config, chunk_name, report, current_inputs)
    _validate_chunk_pngs(config, chunk_dir, artifacts, report)
    _validate_chunk_glb(chunk_dir, artifacts, chunk_name, report)
    return report


def _artifact_records(
    chunk_dir: Path, artifacts: dict[str, str]
) -> dict[str, dict[str, object]]:
    records = {}
    for key, filename in artifacts.items():
        path = chunk_dir / filename
        if not path.is_file():
            raise ValueError(f"missing regular artifact: {path}")
        records[key] = {
            "filename": filename,
            "size_bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        }
    return records


def _completion_marker_payload(
    config: FullSceneConfig,
    chunk_name: str,
    chunk_dir: Path,
    artifacts: dict[str, str],
    current_inputs: dict[str, object],
) -> dict[str, object]:
    return {
        "version": 1,
        "chunk_name": chunk_name,
        "parameters": _full_scene_parameters(config),
        "inputs": current_inputs,
        "artifacts": _artifact_records(chunk_dir, artifacts),
    }


def write_chunk_completion_marker(
    config: FullSceneConfig,
    chunk_name: str,
    current_inputs: dict[str, object],
) -> None:
    chunk_dir = config.output_dir / "chunks" / chunk_name
    payload = _completion_marker_payload(
        config,
        chunk_name,
        chunk_dir,
        expected_chunk_artifacts(chunk_name),
        current_inputs,
    )
    _write_json_atomic(chunk_dir / COMPLETION_MARKER, payload)


def _validate_completion_marker(
    config: FullSceneConfig,
    chunk_name: str,
    chunk_dir: Path,
    artifacts: dict[str, str],
    current_inputs: dict[str, object],
) -> None:
    marker_path = chunk_dir / COMPLETION_MARKER
    if not marker_path.is_file():
        raise ValueError(f"completion marker is missing: {marker_path}")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"completion marker cannot be decoded: {exc}"
        ) from exc
    if not isinstance(marker, dict):
        raise ValueError("completion marker root must be an object")
    _require_finite_json(marker, "completion marker")
    expected = _completion_marker_payload(
        config, chunk_name, chunk_dir, artifacts, current_inputs
    )
    if marker != expected:
        raise ValueError(
            "completion marker does not match current parameters, inputs, "
            "or artifact hashes"
        )


def validate_completion_markers(
    config: FullSceneConfig,
    chunk_names: Sequence[str],
    current_inputs: dict[str, object],
) -> None:
    for chunk_name in chunk_names:
        chunk_dir = config.output_dir / "chunks" / chunk_name
        _validate_completion_marker(
            config,
            chunk_name,
            chunk_dir,
            expected_chunk_artifacts(chunk_name),
            current_inputs,
        )


def validate_resumable_chunk(
    config: FullSceneConfig,
    chunk_name: str,
    *,
    current_inputs: dict[str, object] | None = None,
) -> ChunkValidation:
    try:
        report = _validate_resumable_chunk(
            config, chunk_name, current_inputs
        )
    except Exception as exc:
        return ChunkValidation(False, str(exc))
    return ChunkValidation(True, "validated", report)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _load_merge_expectation(
    path: Path, chunk_name: str
) -> _MergeExpectation:
    loaded = load_glb_scene(path)
    if len(loaded.parts) != 1:
        raise ValueError(f"{path} must contain exactly one geometry part")
    part = loaded.parts[0]
    if part.name != chunk_name:
        raise ValueError(
            f"{path} part name {part.name!r} does not match {chunk_name!r}"
        )
    atlas_rgba = np.array(
        part.base_color.convert("RGBA"),
        dtype=np.uint8,
        copy=True,
        order="C",
    )
    material = _clone_material_with_atlas(part.material, atlas_rgba)
    return _MergeExpectation(
        part=part,
        atlas_rgba=atlas_rgba,
        material_snapshot=_snapshot_material_contract(
            material, atlas_rgba
        ),
    )


def _mesh_from_expectation(expectation: _MergeExpectation) -> trimesh.Trimesh:
    part = expectation.part
    material = _clone_material_with_atlas(
        part.material, expectation.atlas_rgba
    )
    return trimesh.Trimesh(
        vertices=part.vertices_world,
        faces=part.faces,
        vertex_normals=part.normals_world,
        visual=TextureVisuals(uv=part.uv, material=material),
        process=False,
        maintain_order=True,
    )


def validate_merged_scene(
    path: Path,
    expectations: dict[str, _MergeExpectation],
) -> None:
    loaded = load_glb_scene(path)
    actual = {part.name: part for part in loaded.parts}
    if len(actual) != len(loaded.parts):
        raise ValueError("merged GLB contains duplicate geometry names")
    if set(actual) != set(expectations):
        raise ValueError(
            "merged GLB geometry names do not match expected chunk names"
        )

    for chunk_name, expectation in expectations.items():
        expected = expectation.part
        part = actual[chunk_name]
        if not np.array_equal(part.faces, expected.faces):
            raise ValueError(f"merged GLB changed {chunk_name} faces")
        _validate_float_roundtrip(
            part.vertices_world,
            expected.vertices_world,
            3,
            f"{chunk_name} vertices",
        )
        _validate_float_roundtrip(
            part.uv, expected.uv, 2, f"{chunk_name} UV"
        )
        _validate_float_roundtrip(
            part.normals_world,
            expected.normals_world,
            3,
            f"{chunk_name} normals",
            unit_vectors=True,
        )
        _validate_material(part.material, expectation.material_snapshot)


def merge_textured_chunks(
    chunk_names: Sequence[str],
    chunk_paths: dict[str, Path],
    destination: Path,
    *,
    expected_vertex_count: int | None = None,
    expected_face_count: int | None = None,
    pre_publish_validator: Callable[[], None] | None = None,
) -> MergeResult:
    names = sort_chunk_names(chunk_names)
    if set(names) != set(chunk_paths):
        raise ValueError("chunk_paths must match chunk_names exactly")
    destination = Path(destination)
    if destination.suffix.lower() != ".glb":
        raise ValueError("destination must have a .glb suffix")
    destination.parent.mkdir(parents=True, exist_ok=True)

    expectations: dict[str, _MergeExpectation] = {}
    scene = trimesh.Scene()
    for chunk_name in names:
        expectation = _load_merge_expectation(
            Path(chunk_paths[chunk_name]), chunk_name
        )
        expectations[chunk_name] = expectation
        scene.add_geometry(
            _mesh_from_expectation(expectation),
            node_name=chunk_name,
            geom_name=chunk_name,
            transform=np.eye(4),
        )

    vertex_count = sum(
        len(expectation.part.vertices_world)
        for expectation in expectations.values()
    )
    face_count = sum(
        len(expectation.part.faces) for expectation in expectations.values()
    )
    if (
        expected_vertex_count is not None
        and vertex_count != expected_vertex_count
    ) or (
        expected_face_count is not None and face_count != expected_face_count
    ):
        raise ValueError(
            "chunk GLBs do not match expected geometry totals: "
            f"vertices={vertex_count}/{expected_vertex_count}, "
            f"faces={face_count}/{expected_face_count}"
        )

    payload = trimesh.exchange.gltf.export_glb(
        scene,
        include_normals=True,
        unitize_normals=False,
    )
    if not isinstance(payload, bytes):
        raise ValueError("trimesh GLB export did not return bytes")

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}-merge-",
        suffix=".glb",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    replaced = False
    try:
        with os.fdopen(file_descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        validate_merged_scene(temporary, expectations)
        if pre_publish_validator is not None:
            pre_publish_validator()
        os.replace(temporary, destination)
        replaced = True
        _fsync_directory(destination.parent)
    finally:
        if not replaced:
            try:
                os.close(file_descriptor)
            except OSError:
                pass
            temporary.unlink(missing_ok=True)

    return MergeResult(
        path=destination,
        chunk_names=names,
        geometry_count=len(names),
        vertex_count=vertex_count,
        face_count=face_count,
        size_bytes=destination.stat().st_size,
        sha256=_file_sha256(destination),
    )


def _run_bake_process(command: Sequence[str], logger: RunLogger) -> None:
    logger.write("$ " + shlex.join(command))
    process = subprocess.Popen(
        tuple(command),
        cwd=REPOSITORY_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if process.stdout is None:
        process.kill()
        raise RuntimeError("failed to capture bake process output")
    try:
        for line in process.stdout:
            logger.write(line.rstrip("\n"))
        return_code = process.wait()
    except BaseException:
        try:
            process.terminate()
        except OSError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    if return_code:
        raise RuntimeError(
            f"texture bake failed with exit code {return_code}"
        )


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    replaced = False
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        replaced = True
        _fsync_directory(path.parent)
    finally:
        if not replaced:
            try:
                os.close(descriptor)
            except OSError:
                pass
            temporary.unlink(missing_ok=True)


def _chunk_summary(
    config: FullSceneConfig,
    chunk_name: str,
    status: str,
    report: dict[str, object],
) -> dict[str, object]:
    chunk_dir = config.output_dir / "chunks" / chunk_name
    artifacts = expected_chunk_artifacts(chunk_name)
    report_path = chunk_dir / artifacts["report"]
    return {
        "chunk_name": chunk_name,
        "status": status,
        "outputs": {
            key: str(chunk_dir / filename)
            for key, filename in artifacts.items()
        },
        "report_path": str(report_path),
        "report_sha256": _file_sha256(report_path),
        "selected": report["selected"],
        "observed_faces": report["observed_faces"],
        "atlas_covered_texels": report["atlas_covered_texels"],
        "covered_texel_provenance": report["covered_texel_provenance"],
        "gutter_filled": report["gutter_filled"],
        "region_selection": report["region_selection"],
        "projected_camera_switches": report[
            "projected_camera_switches"
        ],
        "prepublication_seconds": report["prepublication_seconds"],
    }


def _aggregate_reports(
    reports: Sequence[dict[str, object]],
) -> dict[str, int]:
    provenance = tuple(
        report["covered_texel_provenance"] for report in reports
    )
    return {
        "vertex_count": sum(
            int(report["selected"]["vertex_count"]) for report in reports
        ),
        "face_count": sum(
            int(report["selected"]["face_count"]) for report in reports
        ),
        "direct_projected": sum(
            int(item["direct_projected"]["count"]) for item in provenance
        ),
        "padding_filled": sum(
            int(item["padding_filled"]["count"]) for item in provenance
        ),
        "gutter_filled": sum(
            int(report["gutter_filled"]["count"]) for report in reports
        ),
        "unchanged_original_fallback": sum(
            int(item["unchanged_original_fallback"]["count"])
            for item in provenance
        ),
    }


def _full_scene_parameters(config: FullSceneConfig) -> dict[str, object]:
    return {
        "visibility_size": config.visibility_size,
        "atlas_size": config.atlas_size,
        "padding_pixels": config.padding_pixels,
        "gutter_padding_pixels": config.gutter_padding_pixels,
        "sample_chunk": config.sample_chunk,
        "region_max_normal_angle": config.region_max_normal_angle,
        "region_min_camera_coverage": config.region_min_camera_coverage,
        "near": config.near,
        "far": config.far,
        "device": config.device,
        "scene_frame": "glb-zup",
    } | ({"connect_uv_seams": True} if config.connect_uv_seams else {}) | (
        {"recover_subpixel_faces": True} if config.recover_subpixel_faces else {}
    ) | (
        {"subpixel_depth_rtol": config.subpixel_depth_rtol}
        if config.recover_subpixel_faces and config.subpixel_depth_rtol != 1e-5 else {}
    ) | (
        {"flat_surface_score_floor": config.flat_surface_score_floor}
        if config.flat_surface_score_floor else {}
    )


def run_full_scene(
    config: FullSceneConfig, *, stream: TextIO = sys.stdout
) -> int:
    _validate_core_inputs(config)
    chunk_names = discover_chunk_names(
        config.scene_dir / "chunk_transforms.json"
    )
    validate_scene_chunk_names(config, chunk_names)
    if not config.dry_run:
        if config.mode not in ("resume", "force"):
            raise ValueError("mode must be 'resume' or 'force'")
        if not config.python.is_file():
            raise FileNotFoundError(
                f"configured Python interpreter does not exist: {config.python}"
            )
    else:
        print(
            f"[dry-run] 发现 {len(chunk_names)} 个 chunk: "
            + ", ".join(chunk_names),
            file=stream,
        )
        for chunk_name in chunk_names:
            print(
                shlex.join(build_bake_command(config, chunk_name)), file=stream
            )
        print(
            "[dry-run] 全部 chunk 验证后合并至: "
            f"{config.output_dir / 'scene_region_textured.glb'}",
            file=stream,
        )
        return 0

    started = time.perf_counter()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "chunks").mkdir(exist_ok=True)
    with OutputRunLock(
        config.output_dir / ".full_scene_run.lock"
    ), RunLogger(config.output_dir / "run.log", stream) as logger:
        logger.write(
            f"发现 {len(chunk_names)} 个 chunk: " + ", ".join(chunk_names)
        )
        logger.write(f"运行模式: {config.mode}")
        current_inputs = build_current_input_summary(config)
        reports: list[dict[str, object]] = []
        statuses: list[str] = []

        for position, chunk_name in enumerate(chunk_names, start=1):
            validation = None
            if config.mode == "resume":
                validation = validate_resumable_chunk(
                    config,
                    chunk_name,
                    current_inputs=current_inputs,
                )
            if validation is not None and validation.valid:
                logger.write(
                    f"[{position}/{len(chunk_names)}] {chunk_name}: "
                    "复用已验证结果"
                )
                report = validation.report
                status = "reused"
            else:
                reason = (
                    "强制重算"
                    if validation is None
                    else f"需要重算（{validation.reason}）"
                )
                logger.write(
                    f"[{position}/{len(chunk_names)}] {chunk_name}: {reason}"
                )
                _run_bake_process(
                    build_bake_command(config, chunk_name), logger
                )
                write_chunk_completion_marker(
                    config, chunk_name, current_inputs
                )
                validation = validate_resumable_chunk(
                    config,
                    chunk_name,
                    current_inputs=current_inputs,
                )
                if not validation.valid:
                    raise RuntimeError(
                        f"{chunk_name} failed post-bake validation: "
                        f"{validation.reason}"
                    )
                report = validation.report
                status = "recomputed"
            if report is None:
                raise RuntimeError(f"{chunk_name} validation returned no report")
            reports.append(report)
            statuses.append(status)

        verified_inputs = build_current_input_summary(config)
        if verified_inputs != current_inputs:
            raise RuntimeError(
                "full-scene inputs changed during processing; refusing to merge"
            )
        aggregate = _aggregate_reports(reports)
        chunk_summaries = [
            _chunk_summary(config, name, status, report)
            for name, status, report in zip(
                chunk_names, statuses, reports, strict=True
            )
        ]
        logger.write("所有 chunk 已验证，开始合并完整场景")
        chunk_paths = {
            chunk_name: (
                config.output_dir
                / "chunks"
                / chunk_name
                / f"{chunk_name}_best_view_textured.glb"
            )
            for chunk_name in chunk_names
        }
        merged = merge_textured_chunks(
            chunk_names,
            chunk_paths,
            config.output_dir / "scene_region_textured.glb",
            expected_vertex_count=aggregate["vertex_count"],
            expected_face_count=aggregate["face_count"],
            pre_publish_validator=lambda: validate_completion_markers(
                config, chunk_names, current_inputs
            ),
        )
        full_report: dict[str, object] = {
            "scene_dir": str(config.scene_dir),
            "output_dir": str(config.output_dir),
            "mode": config.mode,
            "parameters": _full_scene_parameters(config),
            "inputs": current_inputs,
            "chunk_names": list(chunk_names),
            "chunks": chunk_summaries,
            "aggregate": aggregate,
            "merge": {
                "path": str(merged.path),
                "chunk_names": list(merged.chunk_names),
                "geometry_count": merged.geometry_count,
                "vertex_count": merged.vertex_count,
                "face_count": merged.face_count,
                "size_bytes": merged.size_bytes,
                "sha256": merged.sha256,
                "validated": True,
            },
            "runtime_seconds": float(time.perf_counter() - started),
        }
        _write_json_atomic(
            config.output_dir / "full_scene_report.json", full_report
        )
        logger.write(
            "完整场景完成: "
            f"{merged.path}（{merged.geometry_count} 个 chunk）"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    config = config_from_arguments(arguments)
    return run_full_scene(config)


if __name__ == "__main__":
    raise SystemExit(main())
