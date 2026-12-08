"""Command-line entry points for observation-guided texture projection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import warnings
from pathlib import Path
from typing import BinaryIO, Callable, Sequence

import numpy as np
import torch
from PIL import Image

try:
    from nb_code.texture_projection.atlas_baker import (
        bake_best_view_atlas,
        _fsync_directory,
        export_textured_part_glb,
        pad_projected_texels,
        pad_texture_gutters,
        rasterize_uv_atlas,
        source_camera_diagnostic,
        write_json_atomic,
        write_png_atomic,
    )
    from nb_code.texture_projection.cameras import (
        filter_camera_bundle,
        load_camera_bundle,
    )
    from nb_code.texture_projection.glb_io import load_glb_scene
    from nb_code.texture_projection.ply_preview import (
        DEFAULT_FACE_CHUNK,
        DEFAULT_VERTEX_CHUNK,
        _quick_best_view_assignments_compact,
        _validate_quick_parameters,
        build_compact_scene_arrays,
        color_vertices_from_assignments,
        face_assignments_to_vertex_assignments,
        glb_zup_to_original_world,
        select_scene_parts,
        write_binary_vertex_color_ply,
        write_quick_preview_report,
    )
    from nb_code.texture_projection.rasterizer import _resolve_cuda_device
    from nb_code.texture_projection.regions import (
        build_face_regions,
        projected_camera_switch_statistics,
        regularize_region_assignments,
        region_view_assignments,
        surface_assignment_statistics,
    )
    from nb_code.texture_projection.texture_refinement import (
        refine_observation_high_frequency,
    )
    from nb_code.texture_projection.types import Camera
except ModuleNotFoundError:
    from texture_projection.atlas_baker import (
        bake_best_view_atlas,
        _fsync_directory,
        export_textured_part_glb,
        pad_projected_texels,
        pad_texture_gutters,
        rasterize_uv_atlas,
        source_camera_diagnostic,
        write_json_atomic,
        write_png_atomic,
    )
    from texture_projection.cameras import filter_camera_bundle, load_camera_bundle
    from texture_projection.glb_io import load_glb_scene
    from texture_projection.ply_preview import (
        DEFAULT_FACE_CHUNK,
        DEFAULT_VERTEX_CHUNK,
        _quick_best_view_assignments_compact,
        _validate_quick_parameters,
        build_compact_scene_arrays,
        color_vertices_from_assignments,
        face_assignments_to_vertex_assignments,
        glb_zup_to_original_world,
        select_scene_parts,
        write_binary_vertex_color_ply,
        write_quick_preview_report,
    )
    from texture_projection.rasterizer import _resolve_cuda_device
    from texture_projection.regions import (
        build_face_regions,
        projected_camera_switch_statistics,
        regularize_region_assignments,
        region_view_assignments,
        surface_assignment_statistics,
    )
    from texture_projection.texture_refinement import (
        refine_observation_high_frequency,
    )
    from texture_projection.types import Camera


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preview = subparsers.add_parser(
        "quick-preview",
        help="write a diagnostic best-view vertex-color PLY",
    )
    preview.add_argument("--scene-dir", type=Path, required=True)
    preview.add_argument("--output-dir", type=Path, required=True)
    preview.add_argument("--part-name", default="chunk_007")
    preview.add_argument(
        "--scene-frame",
        choices=("glb-zup", "original-world"),
        default="glb-zup",
        help="coordinate frame stored by scene.glb",
    )
    preview.add_argument("--raster-size", type=int, default=512)
    preview.add_argument("--max-cameras", type=int)
    preview.add_argument("--near", type=float, default=0.01)
    preview.add_argument("--far", type=float, default=1000.0)
    preview.add_argument("--device", default="cuda")
    preview.add_argument("--face-chunk", type=int, default=DEFAULT_FACE_CHUNK)
    preview.add_argument("--vertex-chunk", type=int, default=DEFAULT_VERTEX_CHUNK)
    preview.set_defaults(handler=_run_quick_preview)

    def add_bake_arguments(bake: argparse.ArgumentParser) -> None:
        bake.add_argument("--scene-dir", type=Path, required=True)
        bake.add_argument("--output-dir", type=Path, required=True)
        bake.add_argument(
            "--part-name", default="chunk_007", help="exact GLB part name"
        )
        bake.add_argument(
            "--scene-frame",
            choices=("glb-zup", "original-world"),
            default="glb-zup",
            help="coordinate frame stored by scene.glb",
        )
        bake.add_argument(
            "--visibility-size",
            type=int,
            default=1024,
            help="visibility raster side length",
        )
        bake.add_argument(
            "--atlas-size",
            type=int,
            default=4096,
            help="output atlas side length",
        )
        bake.add_argument(
            "--padding-pixels",
            type=int,
            default=4,
            help="projected texel padding radius",
        )
        bake.add_argument(
            "--gutter-padding-pixels",
            type=int,
            default=0,
            help="final texture dilation radius outside UV coverage",
        )
        bake.add_argument(
            "--sample-chunk",
            type=int,
            default=1_000_000,
            help="atlas sampling chunk size",
        )
        bake.add_argument(
            "--near", type=float, default=0.01, help="visibility near plane"
        )
        bake.add_argument(
            "--far", type=float, default=1000.0, help="visibility far plane"
        )
        bake.add_argument("--device", default="cuda", help="compute device")
        bake.add_argument(
            "--camera-indices",
            nargs="+",
            type=int,
            help="restrict the bake to exact camera indices",
        )
        bake.add_argument(
            "--texture-refinement",
            choices=("replace", "high-frequency-residual"),
            default="replace",
            help="projected texture integration mode",
        )
        bake.add_argument(
            "--refinement-lowpass-sigma",
            type=float,
            default=8.0,
            help="low-frequency residual Gaussian sigma in atlas texels",
        )
        bake.add_argument(
            "--refinement-strength",
            type=float,
            default=1.0,
            help="high-frequency observation residual strength",
        )
        bake.set_defaults(handler=_run_best_view_bake)

    formatter = lambda prog: argparse.ArgumentDefaultsHelpFormatter(
        prog, width=120
    )
    bake = subparsers.add_parser(
        "bake-best-view",
        help="bake a best-view texture into an existing UV atlas",
        formatter_class=formatter,
    )
    add_bake_arguments(bake)
    bake.set_defaults(assignment_mode="face")
    region_bake = subparsers.add_parser(
        "bake-region-view",
        help="bake one consistently selected camera per continuous mesh region",
        formatter_class=formatter,
    )
    add_bake_arguments(region_bake)
    region_bake.add_argument(
        "--region-max-normal-angle",
        type=float,
        default=20.0,
        help="maximum adjacent-face normal angle within a region",
    )
    region_bake.add_argument(
        "--flat-surface-score-floor", type=float, default=0.,
        help="add a [0,1] sharpness prior so flat visible surfaces remain eligible",
    )
    region_bake.add_argument(
        "--subpixel-depth-rtol", type=float, default=1e-5,
        help="relative foreground depth tolerance in [1e-6, 1e-4]",
    )
    region_bake.add_argument(
        "--recover-subpixel-faces", action="store_true",
        help="recover tiny raster-missed faces only at consistent foreground depth",
    )
    region_bake.add_argument(
        "--connect-uv-seams", action="store_true",
        help="connect exact coincident edges for region topology only",
    )
    region_bake.add_argument(
        "--region-min-camera-coverage",
        type=float,
        default=0.60,
        help="minimum visible region area required to select a camera",
    )
    region_bake.add_argument(
        "--region-min-projected-component-area-ratio",
        type=float,
        default=0.0,
        help="remove smaller projected components within each region",
    )
    region_bake.add_argument(
        "--region-max-fallback-hole-area-ratio",
        type=float,
        default=0.0,
        help="fill smaller enclosed fallback components within each region",
    )
    region_bake.set_defaults(assignment_mode="region")
    return parser


def _replace_artifact(source: Path, destination: Path) -> None:
    os.replace(source, destination)


def _unlink_artifact(path: Path) -> None:
    path.unlink(missing_ok=True)


def _best_effort_remove_tree(path: Path) -> BaseException | None:
    try:
        shutil.rmtree(path)
    except BaseException as exc:
        return exc
    return None


def _best_effort_fsync_directory(path: Path) -> None:
    try:
        _fsync_directory(path)
    except BaseException:
        pass


_INPUT_HASH_CHUNK_SIZE = 1024 * 1024


def _stream_file_summary(
    path: Path,
    *,
    chunk_size: int,
    file_opener: Callable[[Path, str], BinaryIO],
) -> dict[str, object]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise FileNotFoundError(f"input is not a regular file: {resolved}")
    digest = hashlib.sha256()
    size_bytes = 0
    with file_opener(resolved, "rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            size_bytes += len(chunk)
    return {
        "path": str(resolved),
        "size_bytes": int(size_bytes),
        "sha256": digest.hexdigest(),
    }


def _validate_hash_chunk_size(chunk_size: int) -> None:
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer")


def _build_core_input_summary(
    scene_path: Path,
    cameras_path: Path,
    transforms_path: Path,
    *,
    chunk_size: int = _INPUT_HASH_CHUNK_SIZE,
    file_opener: Callable[[Path, str], BinaryIO] = open,
) -> dict[str, object]:
    _validate_hash_chunk_size(chunk_size)
    summary: dict[str, object] = {}
    for key, path in (
        ("scene_glb", scene_path),
        ("cameras_json", cameras_path),
        ("chunk_transforms_json", transforms_path),
    ):
        summary[key] = _stream_file_summary(
            Path(path), chunk_size=chunk_size, file_opener=file_opener
        )
    return summary


def _build_camera_image_summary(
    cameras: Sequence[Camera],
    *,
    chunk_size: int = _INPUT_HASH_CHUNK_SIZE,
    file_opener: Callable[[Path, str], BinaryIO] = open,
) -> dict[str, object]:
    _validate_hash_chunk_size(chunk_size)

    image_references: dict[str, tuple[Path, list[int]]] = {}
    reference_count = 0
    for camera in cameras:
        resolved = Path(camera.image_path).resolve(strict=True)
        normalized = os.path.normcase(str(resolved))
        if normalized not in image_references:
            image_references[normalized] = (resolved, [])
        image_references[normalized][1].append(int(camera.index))
        reference_count += 1

    image_files = []
    for normalized in sorted(image_references):
        image_path, camera_indices = image_references[normalized]
        record = _stream_file_summary(
            image_path, chunk_size=chunk_size, file_opener=file_opener
        )
        record["camera_indices"] = sorted(camera_indices)
        image_files.append(record)
    canonical_files = json.dumps(
        image_files,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return {
        "reference_count": int(reference_count),
        "file_count": len(image_files),
        "files": image_files,
        "manifest_sha256": hashlib.sha256(canonical_files).hexdigest(),
        "manifest_digest_rule": (
            "SHA-256 of UTF-8 canonical JSON for files (sorted keys, compact "
            "separators), with files sorted by normalized resolved path"
        ),
    }


def _build_bake_input_summary(
    scene_path: Path,
    cameras_path: Path,
    transforms_path: Path,
    cameras: Sequence[Camera],
    *,
    chunk_size: int = _INPUT_HASH_CHUNK_SIZE,
    file_opener: Callable[[Path, str], BinaryIO] = open,
) -> dict[str, object]:
    summary = _build_core_input_summary(
        scene_path,
        cameras_path,
        transforms_path,
        chunk_size=chunk_size,
        file_opener=file_opener,
    )
    summary["camera_images"] = _build_camera_image_summary(
        cameras,
        chunk_size=chunk_size,
        file_opener=file_opener,
    )
    return summary


class ArtifactRollbackError(RuntimeError):
    """Publication failed and automatic rollback needs manual recovery."""

    def __init__(
        self,
        primary_exception: BaseException,
        recovery_directory: Path,
        failures: Sequence[tuple[str, str, BaseException]],
    ) -> None:
        self.primary_exception = primary_exception
        self.recovery_directory = Path(recovery_directory)
        self.rollback_failures = tuple(failures)
        self.failed_actions = tuple(
            f"{action} {name}: {type(error).__name__}: {error}"
            for action, name, error in self.rollback_failures
        )
        summary = "; ".join(self.failed_actions)
        super().__init__(
            "artifact publication failed and rollback was incomplete; "
            f"recovery data preserved at {self.recovery_directory}; {summary}"
        )


_ROLLBACK_ATTEMPTS = 3


def _retry_rollback_action(
    action: str,
    name: str,
    operation,
    failures: list[tuple[str, str, BaseException]],
) -> None:
    last_error: BaseException | None = None
    for _ in range(_ROLLBACK_ATTEMPTS):
        try:
            operation()
            return
        except BaseException as exc:
            last_error = exc
    assert last_error is not None
    failures.append((action, name, last_error))


def _lstat_identity(path: Path) -> tuple[int, int] | None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return None
    return int(metadata.st_dev), int(metadata.st_ino)


def _retry_restore_backup(
    name: str,
    backup_path: Path,
    final_path: Path,
    failures: list[tuple[str, str, BaseException]],
) -> None:
    try:
        backup_identity = _lstat_identity(backup_path)
    except BaseException as exc:
        failures.append(("inspect backup before restore", name, exc))
        return
    if backup_identity is None:
        failures.append(
            ("restore backup", name, FileNotFoundError(str(backup_path)))
        )
        return

    last_error: BaseException | None = None
    for _ in range(_ROLLBACK_ATTEMPTS):
        try:
            _replace_artifact(backup_path, final_path)
            return
        except BaseException as exc:
            last_error = exc
            try:
                if _lstat_identity(final_path) == backup_identity:
                    return
            except BaseException as identity_error:
                last_error = identity_error
    assert last_error is not None
    failures.append(("restore backup", name, last_error))


def _validate_transaction_artifacts(
    staging_dir: Path,
    output_dir: Path,
    artifact_names: Sequence[str],
) -> tuple[tuple[str, ...], frozenset[str]]:
    if isinstance(artifact_names, (str, bytes)):
        raise ValueError("artifact_names must be a sequence of leaf filenames")
    names = tuple(artifact_names)
    if not names:
        raise ValueError("artifact_names must not be empty")
    if any(not isinstance(name, str) for name in names):
        raise ValueError("artifact_names must contain strings")
    if len(set(names)) != len(names):
        raise ValueError("artifact_names must be unique")
    for name in names:
        if (
            not name
            or name in (".", "..")
            or name.startswith(".")
            or "/" in name
            or "\\" in name
            or Path(name).is_absolute()
            or Path(name).name != name
        ):
            raise ValueError(
                "artifact_names must contain nonhidden leaf filenames"
            )
    for name in names:
        source = staging_dir / name
        try:
            mode = source.stat(follow_symlinks=False).st_mode
        except OSError as exc:
            raise ValueError(
                f"artifact {name!r} must be an existing regular staged file"
            ) from exc
        if not stat.S_ISREG(mode):
            raise ValueError(
                f"artifact {name!r} must be an existing regular staged file"
            )
    existing_finals: set[str] = set()
    for name in names:
        final_path = output_dir / name
        try:
            mode = final_path.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ValueError(
                f"existing final artifact {name!r} must be a regular final file"
            ) from exc
        if not stat.S_ISREG(mode):
            raise ValueError(
                f"existing final artifact {name!r} must be a regular final file"
            )
        existing_finals.add(name)
    return names, frozenset(existing_finals)


def _publish_staged_artifacts(
    staging_dir: Path,
    output_dir: Path,
    artifact_names: Sequence[str],
) -> None:
    """Exception-atomically replace one artifact generation.

    This is not a crash-atomic multi-file filesystem transaction. It prevents
    mixed generations when Python observes an exception and rollback succeeds.
    """
    names, existing_finals = _validate_transaction_artifacts(
        staging_dir, output_dir, artifact_names
    )
    backup_dir = staging_dir / ".recovery-backups"
    backup_dir.mkdir()
    backed_up: set[str] = set()
    journal: list[tuple[str, str]] = []
    try:
        for name in names:
            final_path = output_dir / name
            if name in existing_finals:
                backed_up.add(name)
                journal.append(("backup", name))
                _replace_artifact(final_path, backup_dir / name)
        for name in names:
            journal.append(("publish", name))
            _replace_artifact(staging_dir / name, output_dir / name)
        _fsync_directory(output_dir)
    except BaseException as primary_exception:
        failures: list[tuple[str, str, BaseException]] = []
        for action, name in reversed(journal):
            final_path = output_dir / name
            staged_path = staging_dir / name
            if action == "publish":
                staged_exists = staged_path.exists()
                final_exists = final_path.exists()
                if not staged_exists and final_exists and name not in backed_up:
                    _retry_rollback_action(
                        "remove newly published artifact",
                        name,
                        lambda path=final_path: _unlink_artifact(path),
                        failures,
                    )
            elif action == "backup":
                backup_path = backup_dir / name
                if backup_path.exists():
                    _retry_restore_backup(
                        name,
                        backup_path,
                        final_path,
                        failures,
                    )
                elif not final_path.exists():
                    failures.append(
                        (
                            "reconcile backup intent",
                            name,
                            FileNotFoundError(
                                "neither backup nor original final exists"
                            ),
                        )
                    )
        try:
            _fsync_directory(output_dir)
        except BaseException as exc:
            failures.append(("fsync rollback", str(output_dir), exc))
        if failures:
            raise ArtifactRollbackError(
                primary_exception, staging_dir, failures
            ) from primary_exception
        _best_effort_remove_tree(staging_dir)
        raise

    cleanup_error = _best_effort_remove_tree(staging_dir)
    if cleanup_error is not None or staging_dir.exists():
        warnings.warn(
            "artifact generation committed but postcommit cleanup retained "
            f"recovery data at {staging_dir} (backups: {backup_dir}): "
            f"{cleanup_error}",
            RuntimeWarning,
            stacklevel=2,
        )
    _best_effort_fsync_directory(output_dir)


def _region_selection_report(regions, selection) -> dict[str, object]:
    selected = selection.region_camera >= 0
    face_counts = regions.region_face_count
    areas = regions.region_area
    selected_cameras = np.unique(selection.region_camera[selected])
    per_camera = []
    for camera_id in selected_cameras:
        camera_regions = selection.region_camera == camera_id
        per_camera.append(
            {
                "camera_index": int(camera_id),
                "selected_regions": int(np.count_nonzero(camera_regions)),
                "selected_faces": int(face_counts[camera_regions].sum()),
                "selected_area": float(areas[camera_regions].sum()),
            }
        )

    def distribution(values: np.ndarray) -> dict[str, int | float]:
        return {
            "min": float(values.min()),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(values.max()),
        }

    face_distribution = distribution(face_counts)
    face_distribution = {
        key: int(value) if key in ("min", "max") else value
        for key, value in face_distribution.items()
    }
    return {
        "region_count": int(regions.region_count),
        "selected_region_count": int(np.count_nonzero(selected)),
        "rejected_region_count": int(np.count_nonzero(~selected)),
        "no_camera_region_count": int(np.count_nonzero(~selected)),
        "face_count_distribution": face_distribution,
        "area_distribution": distribution(areas),
        "per_camera": per_camera,
    }


def _region_regularization_report(
    result,
    min_projected_component_area_ratio: float,
    max_fallback_hole_area_ratio: float,
) -> dict[str, object]:
    return {
        "min_projected_component_area_ratio": (
            min_projected_component_area_ratio
        ),
        "max_fallback_hole_area_ratio": max_fallback_hole_area_ratio,
        "removed_component_count": result.removed_component_count,
        "removed_face_count": result.removed_face_count,
        "removed_area": result.removed_area,
        "filled_component_count": result.filled_component_count,
        "filled_face_count": result.filled_face_count,
        "filled_area": result.filled_area,
        "transition_edges_before": result.transition_edges_before,
        "transition_edges_after": result.transition_edges_after,
        "adjacency_edge_count": result.adjacency_edge_count,
        "assigned_face_count_before": result.assigned_face_count_before,
        "assigned_face_count_after": result.assigned_face_count_after,
        "occlusion_revalidated": False,
        "limitation": (
            "Filled fallback components are topology-regularized but their "
            "selected camera is not revalidated against an occlusion depth "
            "buffer; inspect experimental results before broader use."
        ),
    }


def _run_best_view_bake(arguments: argparse.Namespace) -> int:
    total_started = time.perf_counter()
    depth_rtol = getattr(arguments, "subpixel_depth_rtol", 1e-5)
    score_floor = getattr(arguments, "flat_surface_score_floor", 0.)
    if not np.isfinite(score_floor) or not 0. <= score_floor <= 1.:
        raise ValueError("flat surface score floor must be in [0,1]")
    if not np.isfinite(depth_rtol) or not 1e-6 <= depth_rtol <= 1e-4:
        raise ValueError("subpixel depth tolerance must be in [1e-6, 1e-4]")
    if (
        isinstance(arguments.visibility_size, bool)
        or not isinstance(arguments.visibility_size, int)
        or arguments.visibility_size <= 0
    ):
        raise ValueError("visibility_size must be a positive integer")
    visibility_size, _, near, far = _validate_quick_parameters(
        arguments.visibility_size,
        None,
        arguments.near,
        arguments.far,
    )
    for name in ("atlas_size", "sample_chunk"):
        value = getattr(arguments, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if (
        isinstance(arguments.padding_pixels, bool)
        or not isinstance(arguments.padding_pixels, int)
        or arguments.padding_pixels < 0
    ):
        raise ValueError("padding_pixels must be a nonnegative integer")
    atlas_size = int(arguments.atlas_size)
    sample_chunk = int(arguments.sample_chunk)
    padding_pixels = int(arguments.padding_pixels)
    if (
        isinstance(arguments.gutter_padding_pixels, bool)
        or not isinstance(arguments.gutter_padding_pixels, int)
        or arguments.gutter_padding_pixels < 0
    ):
        raise ValueError(
            "gutter_padding_pixels must be a nonnegative integer"
        )
    gutter_padding_pixels = int(arguments.gutter_padding_pixels)
    texture_refinement_mode = str(arguments.texture_refinement)
    if texture_refinement_mode not in (
        "replace",
        "high-frequency-residual",
    ):
        raise ValueError(
            f"unsupported texture_refinement: {texture_refinement_mode}"
        )
    refinement_lowpass_sigma = float(arguments.refinement_lowpass_sigma)
    if (
        not np.isfinite(refinement_lowpass_sigma)
        or refinement_lowpass_sigma <= 0.0
    ):
        raise ValueError("refinement_lowpass_sigma must be positive and finite")
    refinement_strength = float(arguments.refinement_strength)
    if (
        not np.isfinite(refinement_strength)
        or not 0.0 <= refinement_strength <= 2.0
    ):
        raise ValueError("refinement_strength must be finite and in [0, 2]")
    assignment_mode = arguments.assignment_mode
    if assignment_mode not in ("face", "region"):
        raise ValueError(f"unsupported assignment mode: {assignment_mode}")
    region_max_normal_angle = None
    region_min_camera_coverage = None
    min_projected_component_area_ratio = 0.0
    max_fallback_hole_area_ratio = 0.0
    if assignment_mode == "region":
        region_max_normal_angle = float(arguments.region_max_normal_angle)
        region_min_camera_coverage = float(arguments.region_min_camera_coverage)
        min_projected_component_area_ratio = float(
            arguments.region_min_projected_component_area_ratio
        )
        max_fallback_hole_area_ratio = float(
            arguments.region_max_fallback_hole_area_ratio
        )
        if (
            not np.isfinite(region_max_normal_angle)
            or not 0.0 <= region_max_normal_angle <= 180.0
        ):
            raise ValueError("region_max_normal_angle must be in [0, 180]")
        if (
            not np.isfinite(region_min_camera_coverage)
            or not 0.0 <= region_min_camera_coverage <= 1.0
        ):
            raise ValueError("region_min_camera_coverage must be in [0, 1]")
        if (
            not np.isfinite(min_projected_component_area_ratio)
            or not 0.0 <= min_projected_component_area_ratio <= 1.0
        ):
            raise ValueError(
                "region_min_projected_component_area_ratio must be in [0, 1]"
            )
        if (
            not np.isfinite(max_fallback_hole_area_ratio)
            or not 0.0 <= max_fallback_hole_area_ratio <= 1.0
        ):
            raise ValueError(
                "region_max_fallback_hole_area_ratio must be in [0, 1]"
            )

    scene_dir = arguments.scene_dir
    scene_path = scene_dir / "scene.glb"
    cameras_path = scene_dir / "cameras.json"
    transforms_path = scene_dir / "chunk_transforms.json"
    for path in (scene_path, cameras_path, transforms_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    try:
        requested_device = torch.device(arguments.device)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"invalid device: {arguments.device}") from exc
    if requested_device.type == "cuda":
        device = _resolve_cuda_device(requested_device)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        device = requested_device

    def synchronize_cuda() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    timings: dict[str, float] = {}

    def finish_stage(name: str, started: float, *, cuda: bool = False) -> None:
        if cuda:
            synchronize_cuda()
        elapsed = float(time.perf_counter() - started)
        timings[name] = elapsed
        print(f"{name}: {elapsed:.3f}s", flush=True)

    stage_started = time.perf_counter()
    initial_core_summary = _build_core_input_summary(
        scene_path,
        cameras_path,
        transforms_path,
    )
    finish_stage("input_digest", stage_started)

    stage_started = time.perf_counter()
    loaded_scene = load_glb_scene(scene_path)
    scene = select_scene_parts(loaded_scene, arguments.part_name)
    if len(scene.parts) != 1:
        raise ValueError(
            "texture bake requires exactly one selected geometry instance"
        )
    bundle = filter_camera_bundle(
        load_camera_bundle(cameras_path, transforms_path),
        arguments.camera_indices,
    )
    camera_records = bundle.cameras
    vertices, faces, fallback_colors = build_compact_scene_arrays(scene)
    source_vertex_count = int(loaded_scene.vertex_count)
    source_face_count = int(loaded_scene.face_count)
    selected_parts = scene.parts
    part = selected_parts[0]
    selected_vertex_count = int(scene.vertex_count)
    selected_face_count = int(scene.face_count)
    del fallback_colors
    projection_vertices = (
        glb_zup_to_original_world(vertices)
        if arguments.scene_frame == "glb-zup"
        else vertices
    )
    del loaded_scene, scene
    finish_stage("load", stage_started)

    regions = None
    if assignment_mode == "region":
        stage_started = time.perf_counter()
        regions = build_face_regions(
            vertices, faces, region_max_normal_angle,
            connect_uv_seams=getattr(arguments, "connect_uv_seams", False),
        )
        finish_stage("region_construction", stage_started)

    stage_started = time.perf_counter()
    initial_camera_summary = _build_camera_image_summary(
        camera_records,
    )
    input_summary = dict(initial_core_summary)
    input_summary["camera_images"] = initial_camera_summary
    finish_stage("camera_image_digest", stage_started)

    def print_progress(update: dict[str, int | float]) -> None:
        if "pass" in update:
            print(
                f"region pass {update['pass']}/2 camera "
                f"{update['camera_number']}/{update['camera_count']} "
                f"visible_faces={update['visible_faces']}",
                flush=True,
            )
        else:
            print(
                "camera "
                f"{update['camera_number']}/{update['camera_count']} "
                f"visible_faces={update['visible_faces']} "
                f"improved_assignments={update['improved_assignments']} "
                f"elapsed={update['elapsed_seconds']:.1f}s",
                flush=True,
            )

    synchronize_cuda()
    stage_started = time.perf_counter()
    selection = None
    regularization = None
    if assignment_mode == "region":
        selection, best_camera, best_score = region_view_assignments(
            projection_vertices,
            faces,
            bundle,
            regions,
            visibility_size,
            region_min_camera_coverage,
            near,
            far,
            device,
            print_progress,
            recover_subpixel=getattr(arguments, "recover_subpixel_faces", False),
            subpixel_depth_rtol=depth_rtol,
            flat_surface_score_floor=score_floor,
        )
        if (
            min_projected_component_area_ratio > 0.0
            or max_fallback_hole_area_ratio > 0.0
        ):
            regularization = regularize_region_assignments(
                regions,
                selection,
                best_camera,
                best_score,
                min_projected_component_area_ratio=(
                    min_projected_component_area_ratio
                ),
                max_fallback_hole_area_ratio=(
                    max_fallback_hole_area_ratio
                ),
            )
            best_camera = regularization.face_camera
            best_score = regularization.face_score
    else:
        best_camera, best_score = _quick_best_view_assignments_compact(
            projection_vertices,
            faces,
            bundle,
            visibility_size,
            None,
            near,
            far,
            device,
            print_progress,
        )
    finish_stage("visibility_assignment", stage_started, cuda=True)
    observed_face_count = int(np.count_nonzero(best_camera >= 0))
    region_report = None
    if assignment_mode == "region":
        region_report = _region_selection_report(regions, selection)
        region_report["max_normal_angle_degrees"] = region_max_normal_angle
        region_report["min_camera_coverage"] = region_min_camera_coverage
        region_report["connect_uv_seams"] = getattr(arguments, "connect_uv_seams", False)
        region_report["recover_subpixel_faces"] = getattr(arguments, "recover_subpixel_faces", False)
        region_report["subpixel_depth_rtol"] = depth_rtol
        region_report["flat_surface_score_floor"] = score_floor
        # Compare both assignment modes on the same physical graph, not UV charts.
        physical = regions if getattr(arguments, "connect_uv_seams", False) else build_face_regions(
            vertices, faces, region_max_normal_angle, connect_uv_seams=True,
        )
        region_report["surface_assignments"] = surface_assignment_statistics(physical, best_camera)
        del physical

    uv = np.array(part.uv, dtype=np.float32, copy=True, order="C")
    if part.base_color.size == (atlas_size, atlas_size):
        original_atlas = np.array(
            part.base_color, dtype=np.uint8, copy=True, order="C"
        )
    else:
        with part.base_color.resize(
            (atlas_size, atlas_size), Image.Resampling.LANCZOS
        ) as resized:
            original_atlas = np.array(
                resized, dtype=np.uint8, copy=True, order="C"
            )

    synchronize_cuda()
    stage_started = time.perf_counter()
    raster = rasterize_uv_atlas(
        uv,
        faces,
        projection_vertices,
        (atlas_size, atlas_size),
        device,
    )
    finish_stage("uv_rasterization", stage_started, cuda=True)
    coverage = raster.face_ids >= 0
    covered_texel_count = int(np.count_nonzero(coverage))
    standalone_diagnostics: dict[str, np.ndarray] = {}
    if assignment_mode == "region":
        texel_regions = np.full(raster.face_ids.shape, -1, dtype=np.int32)
        texel_region_cameras = np.full(
            raster.face_ids.shape, -1, dtype=np.int32
        )
        covered_faces = raster.face_ids[coverage]
        covered_regions = regions.face_region[covered_faces]
        texel_regions[coverage] = covered_regions
        texel_region_cameras[coverage] = selection.region_camera[covered_regions]
        standalone_diagnostics = {
            "region_ids": source_camera_diagnostic(texel_regions, coverage),
            "region_camera": source_camera_diagnostic(
                texel_region_cameras, coverage
            ),
        }
        if regularization is not None:
            assignment_diagnostic = np.zeros(
                raster.face_ids.shape + (4,), dtype=np.uint8
            )
            covered_changes = regularization.face_change[covered_faces]
            final_projected = best_camera[covered_faces] >= 0
            unchanged_fallback = (covered_changes == 0) & ~final_projected
            unchanged_projected = (covered_changes == 0) & final_projected
            removed = covered_changes < 0
            filled = covered_changes > 0
            assignment_pixels = assignment_diagnostic[coverage]
            assignment_pixels[unchanged_fallback] = [48, 48, 48, 255]
            assignment_pixels[unchanged_projected] = [80, 160, 255, 255]
            assignment_pixels[removed] = [255, 80, 80, 255]
            assignment_pixels[filled] = [80, 255, 120, 255]
            assignment_diagnostic[coverage] = assignment_pixels
            standalone_diagnostics["assignment_regularization"] = (
                assignment_diagnostic
            )
            del assignment_pixels, assignment_diagnostic
        del texel_regions, texel_region_cameras, covered_faces, covered_regions
        del regions, selection
    del projection_vertices, vertices, faces, uv

    stage_started = time.perf_counter()
    baked = bake_best_view_atlas(
        raster,
        best_camera,
        best_score,
        original_atlas,
        bundle,
        sample_chunk=sample_chunk,
    )
    projected_texel_count = int(np.count_nonzero(baked.projected_mask))
    camera_switch_statistics = projected_camera_switch_statistics(
        baked.source_camera, baked.projected_mask
    )
    camera_count = len(bundle.cameras)
    del raster, best_camera, best_score, bundle
    finish_stage("atlas_bake", stage_started)

    refinement_report: dict[str, object] = {"mode": "replace"}
    refinement_alpha_diagnostic = None
    refinement_high_frequency_diagnostic = None
    atlas_before_padding = baked.atlas_rgba
    if texture_refinement_mode == "high-frequency-residual":
        stage_started = time.perf_counter()
        refinement = refine_observation_high_frequency(
            original_atlas,
            baked,
            lowpass_sigma=refinement_lowpass_sigma,
            strength=refinement_strength,
        )
        atlas_before_padding = refinement.atlas_rgba
        refinement_report = {
            "mode": texture_refinement_mode,
            "lowpass_sigma": refinement_lowpass_sigma,
            "strength": refinement_strength,
            "direct_texel_count": refinement.direct_texel_count,
            "changed_texel_count": refinement.changed_texel_count,
            "clipped_channel_count": refinement.clipped_channel_count,
            "mean_absolute_residual": (
                refinement.mean_absolute_residual
            ),
            "p95_absolute_residual": refinement.p95_absolute_residual,
            "max_absolute_residual": refinement.max_absolute_residual,
        }
        refinement_alpha_diagnostic = np.rint(
            np.clip(refinement.alpha, 0.0, 1.0) * np.float32(255.0)
        ).astype(np.uint8)
        refinement_high_frequency_diagnostic = np.empty(
            refinement.high_frequency_rgb.shape, dtype=np.uint8
        )
        for channel in range(3):
            visual = (
                np.float32(127.5)
                + refinement.high_frequency_rgb[..., channel]
                * np.float32(127.5)
            )
            np.clip(visual, 0.0, 255.0, out=visual)
            refinement_high_frequency_diagnostic[..., channel] = np.rint(
                visual
            ).astype(np.uint8)
        del refinement
        finish_stage("texture_refinement", stage_started)
    del original_atlas

    stage_started = time.perf_counter()
    padded_atlas, padding_fill_mask = pad_projected_texels(
        atlas_before_padding,
        baked.projected_mask,
        coverage,
        padding_pixels,
        return_fill_mask=True,
    )
    diagnostic = source_camera_diagnostic(baked.source_camera, coverage)
    padding_filled_texel_count = int(np.count_nonzero(padding_fill_mask))
    unchanged_original_fallback_count = (
        covered_texel_count
        - projected_texel_count
        - padding_filled_texel_count
    )
    if unchanged_original_fallback_count < 0:
        raise RuntimeError("covered texel provenance accounting is inconsistent")
    del padding_fill_mask
    guttered_atlas, gutter_fill_mask = pad_texture_gutters(
        padded_atlas,
        coverage,
        gutter_padding_pixels,
        return_fill_mask=True,
    )
    gutter_filled_texel_count = int(np.count_nonzero(gutter_fill_mask))
    gutter_diagnostic = np.zeros(
        gutter_fill_mask.shape + (4,), dtype=np.uint8
    )
    gutter_diagnostic[gutter_fill_mask] = [255, 255, 255, 255]
    del gutter_fill_mask, padded_atlas
    del coverage, baked, atlas_before_padding
    finish_stage("padding_and_diagnostic", stage_started)

    stage_started = time.perf_counter()
    verified_input_summary = _build_bake_input_summary(
        scene_path,
        cameras_path,
        transforms_path,
        camera_records,
    )
    if verified_input_summary != input_summary:
        raise RuntimeError(
            "bake inputs changed during processing; refusing to publish"
        )
    finish_stage("input_stability_verification", stage_started)
    del verified_input_summary, initial_core_summary, initial_camera_summary

    output_dir = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = _sanitize_output_stem(arguments.part_name)
    output_names = {
        "atlas": f"{output_stem}_best_view_atlas.png",
        "source_camera": f"{output_stem}_source_camera.png",
        "gutter_fill": f"{output_stem}_gutter_fill.png",
        "textured_glb": f"{output_stem}_best_view_textured.glb",
        "report": f"{output_stem}_bake_report.json",
    }
    if texture_refinement_mode == "high-frequency-residual":
        output_names["refinement_alpha"] = (
            f"{output_stem}_refinement_alpha.png"
        )
        output_names["refinement_high_frequency"] = (
            f"{output_stem}_refinement_high_frequency.png"
        )
    artifact_names = tuple(output_names.values())
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_stem}-bake-stage-", dir=output_dir
        )
    )
    stage_started = time.perf_counter()
    try:
        write_png_atomic(staging_dir / output_names["atlas"], guttered_atlas)
        write_png_atomic(
            staging_dir / output_names["source_camera"], diagnostic
        )
        write_png_atomic(
            staging_dir / output_names["gutter_fill"], gutter_diagnostic
        )
        if texture_refinement_mode == "high-frequency-residual":
            write_png_atomic(
                staging_dir / output_names["refinement_alpha"],
                refinement_alpha_diagnostic,
            )
            write_png_atomic(
                staging_dir / output_names["refinement_high_frequency"],
                refinement_high_frequency_diagnostic,
            )
        del refinement_alpha_diagnostic
        del refinement_high_frequency_diagnostic
        del diagnostic, gutter_diagnostic
        export_textured_part_glb(
            staging_dir / output_names["textured_glb"],
            selected_parts,
            guttered_atlas,
        )
        del guttered_atlas, selected_parts, part
        finish_stage("artifact_staging", stage_started)

        atlas_texel_count = atlas_size * atlas_size
        report = {
            "scene": {
                "path": str(scene_path),
                "vertex_count": source_vertex_count,
                "face_count": source_face_count,
            },
            "inputs": input_summary,
            "input_stability": {
                "verified_before_publication": True,
                "method": (
                    "All core inputs and camera source images were hashed "
                    "before computation and re-hashed after their final use; "
                    "publication is refused if either manifest changes."
                ),
            },
            "requested_part_name": arguments.part_name,
            "assignment_mode": assignment_mode,
            "texture_refinement": refinement_report,
            "scene_frame": arguments.scene_frame,
            "selected": {
                "part_count": 1,
                "vertex_count": selected_vertex_count,
                "face_count": selected_face_count,
            },
            "cameras_considered": camera_count,
            "camera_filter": {
                "requested_indices": (
                    None
                    if arguments.camera_indices is None
                    else [int(index) for index in arguments.camera_indices]
                ),
                "resolved_indices": [
                    int(camera.index) for camera in camera_records
                ],
            },
            "observed_faces": {
                "count": observed_face_count,
                "ratio": (
                    observed_face_count / selected_face_count
                    if selected_face_count
                    else 0.0
                ),
            },
            "projected_camera_switches": camera_switch_statistics,
            "atlas_covered_texels": {
                "count": covered_texel_count,
                "ratio": covered_texel_count / atlas_texel_count,
            },
            "covered_texel_provenance": {
                "direct_projected": {
                    "count": projected_texel_count,
                    "ratio_of_covered": (
                        projected_texel_count / covered_texel_count
                        if covered_texel_count
                        else 0.0
                    ),
                },
                "padding_filled": {
                    "count": padding_filled_texel_count,
                    "ratio_of_covered": (
                        padding_filled_texel_count / covered_texel_count
                        if covered_texel_count
                        else 0.0
                    ),
                },
                "unchanged_original_fallback": {
                    "count": unchanged_original_fallback_count,
                    "ratio_of_covered": (
                        unchanged_original_fallback_count / covered_texel_count
                        if covered_texel_count
                        else 0.0
                    ),
                },
            },
            "visibility_size": visibility_size,
            "atlas_size": atlas_size,
            "padding_pixels": padding_pixels,
            "gutter_padding_pixels": gutter_padding_pixels,
            "gutter_filled": {
                "count": gutter_filled_texel_count,
                "ratio_of_atlas": gutter_filled_texel_count / atlas_texel_count,
            },
            "sample_chunk": sample_chunk,
            "near": near,
            "far": far,
            "device": str(device),
            "outputs": output_names,
            "publication": {
                "mode": "exception-atomic-with-recovery",
                "limitation": (
                    "Multi-file publication is not crash-atomic across "
                    "process or filesystem failure; incomplete rollback "
                    "preserves a recovery directory for manual repair."
                ),
            },
            "timing_note": (
                "prepublication_seconds is measured through an initial "
                "staged report serialization; the final report rewrite is "
                "necessarily excluded. Final publication duration is emitted "
                "to stdout and cannot be embedded in the same exception-atomic "
                "report generation."
            ),
        }
        if region_report is not None:
            report["region_selection"] = region_report
            report["standalone_diagnostics"] = {
                "region_ids": f"{output_stem}_region_ids.png",
                "region_camera": f"{output_stem}_region_camera.png",
            }
            if regularization is not None:
                report["region_assignment_regularization"] = (
                    _region_regularization_report(
                        regularization,
                        min_projected_component_area_ratio,
                        max_fallback_hole_area_ratio,
                    )
                )
                report["standalone_diagnostics"][
                    "assignment_regularization"
                ] = f"{output_stem}_assignment_regularization.png"
        if device.type == "cuda":
            synchronize_cuda()
            report["cuda_peak_allocated_bytes"] = int(
                torch.cuda.max_memory_allocated(device)
            )
        serialization_started = time.perf_counter()
        write_json_atomic(staging_dir / output_names["report"], report)
        timings["report_serialization"] = float(
            time.perf_counter() - serialization_started
        )
        report["stage_runtime_seconds"] = dict(timings)
        report["prepublication_seconds"] = float(
            time.perf_counter() - total_started
        )
        write_json_atomic(staging_dir / output_names["report"], report)
        publish_started = time.perf_counter()
        _publish_staged_artifacts(staging_dir, output_dir, artifact_names)
        publication_seconds = time.perf_counter() - publish_started
        print(
            f"artifact_publication: {publication_seconds:.3f}s",
            flush=True,
        )
        if standalone_diagnostics:
            diagnostic_started = time.perf_counter()
            for key, pixels in standalone_diagnostics.items():
                write_png_atomic(
                    output_dir / report["standalone_diagnostics"][key], pixels
                )
            _fsync_directory(output_dir)
            print(
                "standalone_diagnostics: "
                f"{time.perf_counter() - diagnostic_started:.3f}s",
                flush=True,
            )
    except ArtifactRollbackError:
        raise
    except BaseException:
        _best_effort_remove_tree(staging_dir)
        raise
    print(
        "bake summary: "
        f"observed_faces={observed_face_count}/{selected_face_count} "
        f"covered_texels={covered_texel_count}/{atlas_texel_count} "
        f"direct_projected={projected_texel_count} "
        f"padding_filled={padding_filled_texel_count} "
        f"gutter_filled={gutter_filled_texel_count} "
        f"unchanged_fallback={unchanged_original_fallback_count}",
        flush=True,
    )
    print(
        f"end_to_end_seconds: {time.perf_counter() - total_started:.3f}",
        flush=True,
    )
    return 0


def _sanitize_output_stem(part_name: str) -> str:
    output_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", part_name).strip(".-_")
    return output_stem or "part"


def _run_quick_preview(arguments: argparse.Namespace) -> int:
    started = time.perf_counter()
    scene_dir = arguments.scene_dir
    scene_path = scene_dir / "scene.glb"
    cameras_path = scene_dir / "cameras.json"
    transforms_path = scene_dir / "chunk_transforms.json"
    for path in (scene_path, cameras_path, transforms_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    loaded_scene = load_glb_scene(scene_path)
    scene = select_scene_parts(loaded_scene, arguments.part_name)
    bundle = load_camera_bundle(cameras_path, transforms_path)
    vertices, faces, fallback_colors = build_compact_scene_arrays(scene)
    projection_vertices = (
        glb_zup_to_original_world(vertices)
        if arguments.scene_frame == "glb-zup"
        else vertices
    )

    def print_progress(update: dict[str, int | float]) -> None:
        print(
            "camera "
            f"{update['camera_number']}/{update['camera_count']} "
            f"visible_faces={update['visible_faces']} "
            f"improved_assignments={update['improved_assignments']} "
            f"elapsed={update['elapsed_seconds']:.1f}s",
            flush=True,
        )

    best_camera, best_score = _quick_best_view_assignments_compact(
        projection_vertices,
        faces,
        bundle,
        arguments.raster_size,
        arguments.max_cameras,
        arguments.near,
        arguments.far,
        arguments.device,
        print_progress,
    )
    vertex_camera, vertex_score = face_assignments_to_vertex_assignments(
        faces,
        best_camera,
        best_score,
        vertex_count=len(vertices),
        face_chunk=arguments.face_chunk,
    )
    colors = color_vertices_from_assignments(
        projection_vertices,
        vertex_camera,
        fallback_colors,
        bundle,
        vertex_chunk=arguments.vertex_chunk,
    )

    output_dir = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = _sanitize_output_stem(arguments.part_name)
    write_binary_vertex_color_ply(
        output_dir / f"{output_stem}_best_view_mesh.ply",
        vertices,
        faces,
        colors,
        vertex_chunk=arguments.vertex_chunk,
        face_chunk=arguments.face_chunk,
    )
    observed_faces = int((best_camera >= 0).sum())
    observed_vertices = int((vertex_camera >= 0).sum())
    cameras_considered = len(bundle.cameras)
    if arguments.max_cameras is not None:
        cameras_considered = min(cameras_considered, arguments.max_cameras)
    report = {
        "scene": {
            "path": str(scene_path),
            "vertex_count": loaded_scene.vertex_count,
            "face_count": loaded_scene.face_count,
        },
        "requested_part_name": arguments.part_name,
        "scene_frame": arguments.scene_frame,
        "selected": {
            "part_count": len(scene.parts),
            "vertex_count": scene.vertex_count,
            "face_count": scene.face_count,
        },
        "cameras_considered": cameras_considered,
        "observed_faces": {
            "count": observed_faces,
            "ratio": observed_faces / scene.face_count if scene.face_count else 0.0,
        },
        "observed_vertices": {
            "count": observed_vertices,
            "ratio": observed_vertices / scene.vertex_count if scene.vertex_count else 0.0,
        },
        "raster_size": arguments.raster_size,
        "near": arguments.near,
        "far": arguments.far,
        "runtime_seconds": time.perf_counter() - started,
        "limitations": [
            "Diagnostic vertex colors are limited by mesh vertex density.",
            "Visibility is estimated at the configured low square raster size.",
            "Incidence uses an absolute two-sided normal/view cosine for this diagnostic mesh.",
            "Each vertex uses one strongest incident face and one source camera; there is no blending or exposure correction.",
            "A max-cameras cap considers only the first cameras in ascending camera-index order.",
        ],
    }
    write_quick_preview_report(output_dir / "quick_preview_report.json", report)
    del vertex_score
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _build_parser().parse_args(argv)
    return int(arguments.handler(arguments))


if __name__ == "__main__":
    raise SystemExit(main())
