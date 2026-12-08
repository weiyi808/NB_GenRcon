"""
input:
    - sparse structure gen checkpoint
    - shape slat and texture slat checkpoint (either both at resolution 512 or both at resolution 1024)
    - mode: Sage_gt or Scannet_gt
    - path: e.g. <PATH_TO_SAGE_TEST_SET>/renders_room/0a1be5f3 for Sage_gt and <PATH_TO_SCANNETPP_V2_OFFICIAL>/data/2a1b555966 for Scannet_gt
    - output_path
does:
    - gets chunks: inference/get_chunks.py
    - gets images for chunks: inference/get_images.py
    - sets up pipeline (either 512 or 1024 depending on input checkpoints):  genrecon/pipelines/full_scene_images_to_3d.py
    - runs pipeline
    - saves output mesh + coords as .ply
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import torch
from PIL import Image

from genrecon.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
from genrecon.observation_texture.decoder_cache import (
    DecoderInputCache,
    SparseRecord,
    load_decoder_input,
    save_decoder_input,
)
from genrecon.pipelines.full_scene_images_to_3d import FullSceneImagesTo3DPipeline
from genrecon.pipelines.joint_decode import TextureDecodeCapture, TextureDecodeCaptureRequest
from inference.get_chunks import (
    IphoneChunker,
    SageGtChunker,
    ScannetChunker,
    ScannetGtChunker,
    ScannetIphoneChunker,
)
from inference.get_images import (
    IphoneImageSelecter,
    SageImageSelecter,
    ScannetImageSelecter,
    ScannetIphoneImageSelecter,
)
from inference.transform_to_original import (
    save_coords_to_original,
    save_mesh_to_original,
)


def _next_halving_friendly(n: int) -> int:
    """Smallest m >= n such that halving m down to <= 32 never lands on an odd > 32.

    Required by ``cumesh.remeshing.remesh_narrow_band_dc``, which asserts
    ``base_resolution % 2 == 0`` while the resolution is > 32.
    """

    def ok(x: int) -> bool:
        while x > 32:
            if x % 2 != 0:
                return False
            x //= 2
        return True

    while not ok(n):
        n += 1
    return n


def _seed_everything(seed: int) -> None:
    """Seed all global RNGs so the run is reproducible from --seed alone."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _validate_texture_capture_args(args) -> None:
    capture_chunk = getattr(args, "capture_texture_decoder_chunk", None)
    cache_path = getattr(args, "texture_decoder_cache_path", None)
    if (capture_chunk is None) != (cache_path is None):
        raise ValueError(
            "--capture_texture_decoder_chunk and --texture_decoder_cache_path must be provided together"
        )
    for name in ("max_decode_chunks_per_group", "max_decode_inflated_voxels"):
        value = getattr(args, name, None)
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive")


def _capture_target_position(chunk_indices, source_chunk_id: int) -> int:
    try:
        return list(chunk_indices).index(source_chunk_id)
    except ValueError as exc:
        raise ValueError(
            f"source chunk id {source_chunk_id} is not present in sel.chunk_indices={list(chunk_indices)}"
        ) from exc


def _canonical_config_sha256(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _reject_uri_input(value: str | os.PathLike[str], name: str) -> str:
    raw = os.fsdecode(os.fspath(value))
    if urlsplit(raw).scheme:
        raise ValueError(f"{name} must be a local path, not a URI")
    return raw


def _class_path(value) -> str:
    cls = value.__class__
    return f"{cls.__module__}.{cls.__qualname__}"


def _dimension_signature(value) -> tuple:
    dimensions = []
    for name in ("in_channels", "out_channels", "in_features", "out_features"):
        if hasattr(value, name):
            dimensions.append((name, getattr(value, name)))
    weight = getattr(value, "weight", None)
    if isinstance(weight, torch.Tensor):
        dimensions.append(("weight_shape", tuple(weight.shape)))
    return tuple(dimensions)


def _scalar_attribute_signature(value) -> tuple:
    scalar_types = (bool, int, float, str, tuple)
    attributes = []
    for name, item in vars(value).items() if hasattr(value, "__dict__") else ():
        if name.startswith("_") or name == "training":
            continue
        if isinstance(item, scalar_types):
            attributes.append((name, item))
    return tuple(sorted(attributes))


def _module_behavior_signature(value) -> tuple:
    modules = value.named_modules() if hasattr(value, "named_modules") else [("", value)]
    return tuple(
        (name, _class_path(module), _scalar_attribute_signature(module))
        for name, module in modules
    )


def _module_tensor_state_signature(value) -> tuple:
    if not hasattr(value, "named_parameters") or not hasattr(value, "named_buffers"):
        return ()
    parameters = tuple(
        (name, tuple(tensor.shape), tensor.dtype)
        for name, tensor in value.named_parameters(recurse=True)
    )
    buffers = tuple(
        (name, tuple(tensor.shape), tensor.dtype)
        for name, tensor in value.named_buffers(recurse=True)
    )
    return parameters, buffers


def _module_signature(value) -> tuple:
    return (
        _class_path(value),
        _dimension_signature(value),
        _module_tensor_state_signature(value),
        _module_behavior_signature(value),
    )


def _validate_decoder_architecture(actual, configured) -> None:
    if _class_path(actual) != _class_path(configured):
        raise ValueError(
            f"decoder class mismatch: actual={_class_path(actual)} "
            f"configured={_class_path(configured)}"
        )
    for name in ("out_channels", "model_channels", "num_blocks", "use_fp16", "dtype", "pred_subdiv"):
        actual_value = getattr(actual, name, None)
        configured_value = getattr(configured, name, None)
        if actual_value != configured_value:
            raise ValueError(
                f"decoder architecture {name} mismatch: actual={actual_value!r} "
                f"configured={configured_value!r}"
            )
    for name in ("from_latent", "output_layer"):
        actual_signature = _module_signature(getattr(actual, name, None))
        configured_signature = _module_signature(getattr(configured, name, None))
        if actual_signature != configured_signature:
            raise ValueError(
                f"decoder architecture {name} module signature mismatch: "
                f"actual={actual_signature!r} configured={configured_signature!r}"
            )

    actual_levels = [list(level) for level in getattr(actual, "blocks", ())]
    configured_levels = [list(level) for level in getattr(configured, "blocks", ())]
    if len(actual_levels) != len(configured_levels):
        raise ValueError("decoder architecture block level count mismatch")
    for level_index, (actual_level, configured_level) in enumerate(
        zip(actual_levels, configured_levels)
    ):
        if len(actual_level) != len(configured_level):
            raise ValueError(
                f"decoder architecture block count mismatch at level {level_index}"
            )
        for block_index, (actual_block, configured_block) in enumerate(
            zip(actual_level, configured_level)
        ):
            if _class_path(actual_block) != _class_path(configured_block):
                raise ValueError(
                    f"decoder architecture block class mismatch at "
                    f"level {level_index}, index {block_index}: "
                    f"actual={_class_path(actual_block)} "
                    f"configured={_class_path(configured_block)}"
                )
            actual_behavior = _module_behavior_signature(actual_block)
            configured_behavior = _module_behavior_signature(configured_block)
            if actual_behavior != configured_behavior:
                changed_attributes = sorted(
                    {
                        attribute
                        for (_, _, attributes) in actual_behavior + configured_behavior
                        for attribute, _ in attributes
                    }
                )
                raise ValueError(
                    f"decoder architecture block behavior mismatch at "
                    f"level {level_index}, index {block_index}; "
                    f"changed attributes={changed_attributes}"
                )


def _resolve_capture_paths(
    cache_path: str | os.PathLike[str],
    weights_path: str | os.PathLike[str] | None,
    config_path: str | os.PathLike[str],
    source_chunk_id: int,
) -> tuple[Path, Path, Path]:
    cache_raw = _reject_uri_input(cache_path, "texture decoder cache path")
    config_raw = _reject_uri_input(config_path, "texture decoder config path")
    weights_raw = (
        _reject_uri_input(weights_path, "texture decoder weights path")
        if weights_path is not None
        else None
    )
    cache_input = Path(cache_raw).expanduser()
    weights_input = (
        Path(weights_raw).expanduser()
        if weights_raw is not None
        else cache_input.parent / f"chunk_{source_chunk_id:03d}.decoder.pt"
    )
    config_input = Path(config_raw).expanduser()
    if cache_input.is_symlink() or weights_input.is_symlink():
        raise ValueError("texture decoder cache and weights destinations must not be symlinks")
    if config_input.is_symlink():
        raise ValueError("texture decoder config path must not be a symlink")
    cache_destination = cache_input.resolve(strict=False)
    weights_destination = weights_input.resolve(strict=False)
    config_destination = config_input.resolve(strict=False)
    if not config_destination.exists() or not config_destination.is_file():
        raise ValueError("texture decoder config path must be an existing regular file")
    if len({cache_destination, weights_destination, config_destination}) != 3:
        raise ValueError(
            "texture decoder config, cache, and weights paths must all be different"
        )
    for name, destination in (
        ("cache", cache_destination),
        ("weights", weights_destination),
    ):
        if destination.exists() and not destination.is_file():
            raise ValueError(f"texture decoder {name} destination must be a regular file")
    return cache_destination, weights_destination, config_destination


def _save_decoder_weights_atomic(path: str | os.PathLike[str], state_dict: dict[str, torch.Tensor]) -> str:
    destination = Path(_reject_uri_input(path, "decoder weights path"))
    if destination.is_symlink():
        raise ValueError("decoder weights destination must not be a symlink")
    destination.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {
        key: value.detach().contiguous().cpu().clone()
        for key, value in state_dict.items()
    }
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(cpu_state, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    if destination.is_symlink() or not destination.is_file():
        raise ValueError("decoder weights destination must be a regular file")
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def _decoder_state_matches_config(loaded_decoder, configured_decoder) -> None:
    loaded = loaded_decoder.state_dict()
    configured = configured_decoder.state_dict()
    if set(loaded) != set(configured):
        raise ValueError("texture decoder state_dict keys do not match decoder config")
    for key in loaded:
        if loaded[key].shape != configured[key].shape:
            raise ValueError(
                f"texture decoder state_dict shape mismatch for {key}: "
                f"loaded={tuple(loaded[key].shape)} configured={tuple(configured[key].shape)}"
            )


class _TextureCapturePublication(list):
    """Hold a capture transaction until its decoder pair can be published."""

    def __init__(
        self,
        cache_destination: Path,
        weights_destination: Path,
        temporary_cache: Path,
        temporary_weights: Path,
        backup_cache: Path,
        weights_sha256: str,
    ) -> None:
        super().__init__()
        self.cache_destination = cache_destination
        self.weights_destination = weights_destination
        self.temporary_cache = temporary_cache
        self.temporary_weights = temporary_weights
        self.backup_cache = backup_cache
        self.weights_sha256 = weights_sha256
        self._published = False

    @staticmethod
    def _remove(path: Path) -> None:
        path.unlink(missing_ok=True)

    def abort(self) -> None:
        if self._published:
            return
        self._remove(self.temporary_cache)
        self._remove(self.temporary_weights)
        self._remove(self.backup_cache)

    def publish(self) -> None:
        if self._published:
            return
        if len(self) != 1:
            raise RuntimeError("texture decoder capture callback must fire exactly once")
        if not self.temporary_cache.is_file() or not self.temporary_weights.is_file():
            raise RuntimeError("texture decoder capture temporary pair is incomplete")
        cached = load_decoder_input(self.temporary_cache)
        actual_weights_sha256 = hashlib.sha256(self.temporary_weights.read_bytes()).hexdigest()
        if cached.decoder_checkpoint_sha256 != actual_weights_sha256:
            raise RuntimeError("texture decoder cache and weights digests do not match")
        if actual_weights_sha256 != self.weights_sha256:
            raise RuntimeError("texture decoder weights digest changed during capture")
        if self.backup_cache.exists():
            raise RuntimeError("texture decoder cache backup path already exists")

        cache_published = False
        try:
            if self.cache_destination.exists():
                os.replace(self.cache_destination, self.backup_cache)
            os.replace(self.temporary_weights, self.weights_destination)
            os.replace(self.temporary_cache, self.cache_destination)
            cache_published = True
            if not self.cache_destination.is_file() or not self.weights_destination.is_file():
                raise RuntimeError("published texture decoder pair is not regular files")
            self._published = True
        except Exception:
            # The cache is the validity marker. Once the old cache has moved,
            # never restore it alongside newly published weights.
            if not cache_published:
                self._remove(self.cache_destination)
            raise
        finally:
            self._remove(self.temporary_cache)
            self._remove(self.temporary_weights)
            self._remove(self.backup_cache)


def _prepare_texture_decoder_capture(
    pipeline,
    source_chunk_id: int,
    target_chunk_position: int,
    cache_path: str | os.PathLike[str],
    weights_path: str | os.PathLike[str] | None,
    config_path: str | os.PathLike[str],
) -> tuple[TextureDecodeCaptureRequest, Path, Path, str, str, list[TextureDecodeCapture]]:
    cache_destination, weights_destination, config_destination = _resolve_capture_paths(
        cache_path,
        weights_path,
        config_path,
        source_chunk_id,
    )
    with config_destination.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    decoder_spec = config.get("models", {}).get("decoder")
    if (
        not isinstance(decoder_spec, dict)
        or decoder_spec.get("name") != "SparseUnetVaeDecoder"
        or not isinstance(decoder_spec.get("args"), dict)
    ):
        raise ValueError("texture decoder config must contain models.decoder.args")
    configured_decoder = SparseUnetVaeDecoder(**decoder_spec["args"])
    loaded_decoder = pipeline.models["tex_slat_decoder"]
    _validate_decoder_architecture(loaded_decoder, configured_decoder)
    _decoder_state_matches_config(loaded_decoder, configured_decoder)
    capture_token = uuid.uuid4().hex
    temporary_weights = weights_destination.with_name(
        f".{weights_destination.name}.{capture_token}.capture.tmp"
    )
    temporary_cache = cache_destination.with_name(
        f".{cache_destination.name}.{capture_token}.capture.tmp"
    )
    backup_cache = cache_destination.with_name(
        f".{cache_destination.name}.{capture_token}.capture.backup"
    )
    decoder_checkpoint_sha256 = _save_decoder_weights_atomic(
        temporary_weights,
        loaded_decoder.state_dict(),
    )
    decoder_config_sha256 = _canonical_config_sha256(config)
    captures = _TextureCapturePublication(
        cache_destination,
        weights_destination,
        temporary_cache,
        temporary_weights,
        backup_cache,
        decoder_checkpoint_sha256,
    )

    def callback(capture: TextureDecodeCapture) -> None:
        cache = DecoderInputCache(
            latent=SparseRecord(capture.latent.coords, capture.latent.feats),
            guide_subs=tuple(
                SparseRecord(guide.coords, guide.feats) for guide in capture.guide_subs
            ),
            stage_coords=capture.stage_coords,
            original_output=SparseRecord(
                capture.original_output.coords,
                capture.original_output.feats,
            ),
            owned_output_mask=capture.owned_output_mask,
            decoder_config_sha256=decoder_config_sha256,
            decoder_checkpoint_sha256=decoder_checkpoint_sha256,
        )
        save_decoder_input(temporary_cache, cache)
        if temporary_cache.is_symlink() or not temporary_cache.is_file():
            raise ValueError("texture decoder cache destination must be a regular file")
        captures.append(capture)

    request = TextureDecodeCaptureRequest(target_chunk_position, callback)
    return (
        request,
        cache_destination,
        weights_destination,
        decoder_config_sha256,
        decoder_checkpoint_sha256,
        captures,
    )


MODES = {
    "Sage_gt": (SageGtChunker, SageImageSelecter, lambda p: p / "transforms.json"),
    "Scannet_gt": (
        ScannetGtChunker,
        ScannetImageSelecter,
        lambda p: p / "dslr" / "nerfstudio" / "transforms_undistorted.json",
    ),
    "Scannet_colmap": (
        ScannetChunker,
        ScannetImageSelecter,
        lambda p: p / "dslr" / "nerfstudio" / "transforms_undistorted.json",
    ),
    "Scannet_iphone": (
        ScannetIphoneChunker,
        ScannetIphoneImageSelecter,
        lambda p: p / "iphone" / "colmap" / "cameras.txt",
    ),
    "Iphone": (
        IphoneChunker,
        IphoneImageSelecter,
        lambda p: p / "colmap" / "cameras.txt",
    ),
}


def _save_plys(
    out_path: Path,
    scene_mesh,
    coords_list,
    coords_resolution: int,
    chunk_indices,
    *,
    mesh_transform: torch.Tensor,
    coords_transform,
    label: str,
) -> None:
    """Save the merged mesh + per-chunk coords as .ply under ``out_path``.

    ``mesh_transform`` lifts the mesh; ``coords_transform(chunk_idx)`` returns
    the per-chunk transform for its coords (identity for the chunk-local save,
    ``m_c2o[chunk_idx]`` for the world save).
    """
    save_mesh_to_original(out_path / "mesh.ply", scene_mesh, mesh_transform)
    print(label)
    for coords, chunk_idx in zip(coords_list, chunk_indices):
        save_coords_to_original(
            out_path / f"coords_{chunk_idx:03d}.ply", coords, coords_resolution, coords_transform(chunk_idx)
        )


def _save_to_glb_inputs(
    out_path: Path,
    scene_mesh,
    *,
    vertices: torch.Tensor,
    voxel_size: float,
    origin,
    label: str,
) -> None:
    """Build the chunked-GLB conversion inputs and save them to ``to_glb_inputs.pt``.

    The grid is padded up to satisfy the remesh halving constraint (see
    ``_next_halving_friendly``). ``vertices``/``voxel_size``/``origin`` must
    already be in the target frame (chunk-local or world); ``label`` is a prefix
    for the log line (e.g. ``"chunk-local "`` or ``""``).
    """
    gx, gy, gz = (int(v) for v in scene_mesh.voxel_shape[2:])
    gx_p, gy_p, gz_p = (_next_halving_friendly(v) for v in (gx, gy, gz))
    if (gx_p, gy_p, gz_p) != (gx, gy, gz):
        print(f"[chunked] padding grid ({gx}, {gy}, {gz}) → ({gx_p}, {gy_p}, {gz_p}) for remesh halving constraint")
    aabb = [
        list(origin),
        [origin[i] + (gx_p, gy_p, gz_p)[i] * voxel_size for i in range(3)],
    ]
    to_glb_inputs = {
        "vertices": vertices.detach().cpu(),
        "faces": scene_mesh.faces.detach().cpu(),
        "attr_volume": scene_mesh.attrs.detach().cpu(),
        "coords": scene_mesh.coords.detach().cpu(),
        "attr_layout": scene_mesh.layout,
        "aabb": aabb,
        "voxel_size": voxel_size,
    }
    torch.save(to_glb_inputs, out_path / "to_glb_inputs.pt")
    print(f"[chunked] saved {label}to_glb_inputs to {out_path / 'to_glb_inputs.pt'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=list(MODES))
    parser.add_argument("--path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--ss_ckpt", default=None)
    parser.add_argument("--shape_ckpt", default=None)
    parser.add_argument("--tex_ckpt", default=None)
    parser.add_argument("--capture_texture_decoder_chunk", type=int, default=None)
    parser.add_argument("--texture_decoder_cache_path", default=None)
    parser.add_argument(
        "--texture_decoder_weights_path",
        default=None,
        help="Local path for the atomically saved base texture decoder weights. "
        "Defaults to sibling chunk_<source>.decoder.pt.",
    )
    parser.add_argument(
        "--texture_decoder_config",
        default="configs/scvae/tex_vae_next_dc_f16c32_fp16_ft_512.json",
    )
    parser.add_argument("--max_decode_chunks_per_group", type=_positive_int, default=None)
    parser.add_argument("--max_decode_inflated_voxels", type=_positive_int, default=None)
    parser.add_argument("--pipeline", choices=["512", "1024"], default="512")
    parser.add_argument(
        "--pipeline_config",
        default=None,
        help="Path to a pipeline config .json (sampler configs etc). "
        "Defaults to ImagesTo3DPipeline.DEFAULT_PIPELINE_CONFIG_FILE "
        "(configs/pipelines/original.json).",
    )
    parser.add_argument("--num_imgs_per_scene", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--save_imgs",
        action="store_true",
        help="Save the selected scene images to <output_path>/scene/ and the "
        "per-chunk 2D cond views to <output_path>/chunk_<idx>/cond2d.png.",
    )
    parser.add_argument(
        "--boundary_sensitive_slat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable boundary-sensitive overlap aggregation for shape + tex SLat "
        "(on by default; disable with --no-boundary_sensitive_slat).",
    )
    parser.add_argument(
        "--boundary_width_slat",
        type=int,
        default=1,
        help="Boundary width (in latent voxels) for SLat aggregation.",
    )
    parser.add_argument(
        "--min_overlap_factor",
        type=int,
        default=4,
        help="Sets BaseChunker.min_overlap = min_overlap_factor * atomic_distance "
        "(atomic_distance = 1/16). Integer; default 4 -> 1/4 chunk overlap.",
    )
    parser.add_argument(
        "--occ_threshold",
        type=float,
        default=-1.0,
        help="Threshold applied to SS occupancy logits when extracting coords "
        "(default -1.0, more permissive than sigmoid > 0.5). Higher = more "
        "confident / sparser; lower = more permissive / denser.",
    )
    parser.add_argument(
        "--chunk_size_factor",
        type=float,
        default=1.11,
        help="Override chunk_size = delta_z * chunk_size_factor (default 1.11). "
        "Applied to all multiplicative-chunk modes. Not supported for Sage_gt "
        "(additive chunk_size); passing it explicitly there is an error.",
    )
    parser.add_argument(
        "--colmap_subdir",
        default="colmap",
        help="Subdirectory under --path holding cameras.txt/images.txt/points3D.txt "
        "for mode=Iphone (e.g. colmap_mast3r, colmap_hloc). Ignored for other modes.",
    )
    parser.add_argument(
        "--min_points_per_chunk",
        type=int,
        default=None,
        help="Override the chunker's min-points-per-chunk threshold. ScannetMixin "
        "defaults to 500, which is too aggressive for sparse-point datasets like "
        "vfront_gtpoints_10k (only ~10k pts/scene). Lower to e.g. 30 for those.",
    )
    parser.add_argument(
        "--skip_point_cleaning",
        action="store_true",
        help="Skip the statistical+radius outlier filters in _get_clean_points. "
        "Those filters are tuned for dense COLMAP clouds (millions of pts) and "
        "reject ~all points on sparse GT clouds (e.g. vfront_gtpoints_10k).",
    )
    parser.add_argument(
        "--stat_std_ratio",
        type=float,
        default=None,
        help="Iphone mode only. Override std_ratio for open3d statistical outlier "
        "removal in _get_clean_points (default 2.0). Larger = less aggressive.",
    )
    parser.add_argument(
        "--radius_nb_points",
        type=int,
        default=None,
        help="Iphone mode only. Override nb_points for open3d radius outlier "
        "removal in _get_clean_points (default 10). Smaller = less aggressive.",
    )
    parser.add_argument(
        "--radius_m",
        type=float,
        default=None,
        help="Iphone mode only. Override radius (meters) for open3d radius outlier "
        "removal in _get_clean_points (default 0.1). Larger = less aggressive.",
    )
    parser.add_argument(
        "--validation_crop_idx",
        type=int,
        default=None,
        help="If set, bypass the chunker and read the crop transform from "
        "<path>/../../crops/<scene_id>.json[chunks][idx]. Mesh + to_glb_inputs are "
        "saved in chunk-local coords (matching the validation GT GLB frame). "
        "Sage_gt mode only.",
    )
    parser.add_argument(
        "--center_crop",
        action="store_true",
        help="iPhone modes only: revert to the legacy single-square crop around "
        "the principal point. Default (flag omitted) crops non-square frames "
        "into two square views along the longer axis, doubling the scene-wide "
        "input pool. Ignored for non-iPhone modes.",
    )
    parser.add_argument(
        "--proj_batch_voxels",
        type=int,
        default=None,
        help="Override FullSceneImagesTo3DPipeline.proj_batch_voxels (default "
        "8192). Streams the voxel dim through the global projection+aggregator "
        "in chunks of this size; smaller = lower peak VRAM, more iterations. "
        "Pure performance knob, no numerical effect. Drop to 2048/1024 when "
        "running with very many views (e.g. all-frames iPhone captures).",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        _validate_texture_capture_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    missing = [
        n
        for n, v in [("--ss_ckpt", args.ss_ckpt), ("--shape_ckpt", args.shape_ckpt), ("--tex_ckpt", args.tex_ckpt)]
        if v is None
    ]
    if missing:
        parser.error(f"{', '.join(missing)} required.")

    if args.validation_crop_idx is not None and args.mode != "Sage_gt":
        parser.error("--validation_crop_idx is only supported for --mode Sage_gt.")

    _seed_everything(args.seed)

    scene_path = Path(args.path)
    out_path = Path(args.output_path)
    out_path.mkdir(parents=True, exist_ok=True)

    with (out_path / "args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)

    pipeline = FullSceneImagesTo3DPipeline.from_finetuned(
        stage_models={
            "sparse_structure_flow_model": args.ss_ckpt,
            f"shape_slat_flow_model_{args.pipeline}": args.shape_ckpt,
            f"tex_slat_flow_model_{args.pipeline}": args.tex_ckpt,
        },
        pipeline_config_file=args.pipeline_config,
    )
    if args.proj_batch_voxels is not None:
        pipeline.proj_batch_voxels = args.proj_batch_voxels
    pipeline.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    chunker_cls, selecter_cls, transforms_json = MODES[args.mode]
    if args.mode == "Iphone":
        transforms_json = lambda p, sub=args.colmap_subdir: p / sub / "cameras.txt"
    chunker_kwargs: dict = {"min_overlap_factor": args.min_overlap_factor}
    if args.mode == "Sage_gt":
        # Sage_gt uses additive chunk_size; the multiplicative factor doesn't apply.
        # Silently skip the default, but still error if the user passed it explicitly.
        if any(a == "--chunk_size_factor" or a.startswith("--chunk_size_factor=") for a in sys.argv[1:]):
            parser.error("--chunk_size_factor is not supported for mode=Sage_gt (additive chunk_size).")
    elif args.chunk_size_factor is not None:
        chunker_kwargs["chunk_size_factor"] = args.chunk_size_factor
    if args.mode == "Iphone":
        chunker_kwargs["colmap_subdir"] = args.colmap_subdir
        if args.stat_std_ratio is not None:
            chunker_kwargs["stat_std_ratio"] = args.stat_std_ratio
        if args.radius_nb_points is not None:
            chunker_kwargs["radius_nb_points"] = args.radius_nb_points
        if args.radius_m is not None:
            chunker_kwargs["radius_m"] = args.radius_m
    elif any(v is not None for v in (args.stat_std_ratio, args.radius_nb_points, args.radius_m)):
        parser.error("--stat_std_ratio/--radius_nb_points/--radius_m are Iphone-mode only.")
    if args.min_points_per_chunk is not None:
        chunker_kwargs["min_points_per_chunk"] = args.min_points_per_chunk
    if args.skip_point_cleaning:
        chunker_kwargs["skip_point_cleaning"] = True

    if args.validation_crop_idx is not None:
        scene_id = scene_path.name
        crops_json = scene_path.parent.parent / "crops" / f"{scene_id}.json"
        with crops_json.open("r", encoding="utf-8") as f:
            crops_data = json.load(f)
        crop = crops_data["chunks"][args.validation_crop_idx]
        m_o2c = [torch.tensor(crop["M_original_to_chunk"], dtype=torch.float32)]
        m_c2o = [torch.tensor(crop["M_chunk_to_original"], dtype=torch.float32)]
        rel_t = [torch.zeros(3, dtype=torch.float32)]
        with (out_path / "crop_transform.json").open("w", encoding="utf-8") as f:
            json.dump(crop, f, indent=2)
        print(f"[validation_crop] using crops/{scene_id}.json[chunks][{args.validation_crop_idx}]")
    else:
        _, m_o2c, m_c2o, rel_t = chunker_cls(**chunker_kwargs).get_chunks(scene_path, out_path)
    selecter_kwargs: dict = {}
    if args.mode in ("Scannet_iphone", "Iphone"):
        selecter_kwargs["center_crop"] = args.center_crop
    sel = selecter_cls(**selecter_kwargs).get_images(
        m_o2c,
        transforms_json(scene_path),
        args.num_imgs_per_scene,
        out_path,
        seed=args.seed,
    )
    rel_t_kept = [rel_t[i] for i in sel.chunk_indices]

    capture_request = None
    capture_cache_path = None
    capture_weights_path = None
    capture_config_sha = None
    capture_checkpoint_sha = None
    captures = []
    if args.capture_texture_decoder_chunk is not None:
        try:
            target_chunk_position = _capture_target_position(
                sel.chunk_indices,
                args.capture_texture_decoder_chunk,
            )
            (
                capture_request,
                capture_cache_path,
                capture_weights_path,
                capture_config_sha,
                capture_checkpoint_sha,
                captures,
            ) = _prepare_texture_decoder_capture(
                pipeline,
                args.capture_texture_decoder_chunk,
                target_chunk_position,
                args.texture_decoder_cache_path,
                args.texture_decoder_weights_path,
                args.texture_decoder_config,
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"could not prepare texture decoder capture: {exc}")

    if args.save_imgs:
        scene_dir = out_path / "scene"
        scene_dir.mkdir(parents=True, exist_ok=True)
        for view_idx, img in enumerate(sel.scene_images_1024):
            arr = (img.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            Image.fromarray(arr).save(scene_dir / f"view_{view_idx:03d}.png")
        for chunk_idx, img in zip(sel.chunk_indices, sel.cond2d_images_1024):
            chunk_dir = out_path / f"chunk_{chunk_idx:03d}"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            arr = (img.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            Image.fromarray(arr).save(chunk_dir / "cond2d.png")

    ss_sampler_params: dict = {}

    slat_sampler_params: dict = {}
    if args.boundary_sensitive_slat:
        slat_sampler_params = {"boundary_sensitive": True, "boundary_width": args.boundary_width_slat}
    try:
        scene_mesh, coords_list = pipeline.run(
            sel,
            rel_t_kept,
            seed=args.seed,
            pipeline_type=args.pipeline,
            sparse_structure_sampler_params=ss_sampler_params,
            shape_slat_sampler_params=slat_sampler_params,
            tex_slat_sampler_params=slat_sampler_params,
            occ_threshold=args.occ_threshold,
            capture_request=capture_request,
            max_decode_chunks_per_group=args.max_decode_chunks_per_group,
            max_decode_inflated_voxels=args.max_decode_inflated_voxels,
        )

        if capture_request is not None:
            if not isinstance(captures, _TextureCapturePublication):
                raise RuntimeError("texture decoder capture publication state is missing")
            captures.publish()
            if (
                capture_cache_path is None
                or capture_weights_path is None
                or capture_cache_path.is_symlink()
                or capture_weights_path.is_symlink()
                or not capture_cache_path.is_file()
                or not capture_weights_path.is_file()
            ):
                raise RuntimeError("texture decoder capture did not publish regular cache and weights")
            capture = captures[0]
            print(
                "[texture decoder capture] "
                f"source_chunk={args.capture_texture_decoder_chunk} "
                f"target_position={capture.target_chunk_position} "
                f"group_chunks={list(capture.group_chunk_positions)} "
                f"latent={capture.latent.coords.shape[0]:,} "
                f"output={capture.original_output.coords.shape[0]:,} "
                f"owned={int(capture.owned_output_mask.sum()):,} "
                f"cache={capture_cache_path} weights={capture_weights_path} "
                f"config_sha256={capture_config_sha} checkpoint_sha256={capture_checkpoint_sha}"
            )
    except Exception:
        if isinstance(captures, _TextureCapturePublication):
            captures.abort()
        raise

    coords_resolution = pipeline.models[f"shape_slat_flow_model_{args.pipeline}"].resolution

    if args.validation_crop_idx is not None:
        # Chunk-local save: the GT GLB at crops/<id>_<idx>.glb lives in this exact frame,
        # and m_c2o[0] from the validation JSON is generally rotated, so the axis-aligned
        # world-lift shortcut below would be wrong. Lift later via crop_transform.json.
        identity = torch.eye(4, dtype=torch.float32)
        _save_plys(
            out_path,
            scene_mesh,
            coords_list,
            coords_resolution,
            sel.chunk_indices,
            mesh_transform=identity,
            coords_transform=lambda i: identity,
            label="\n PLY saved (chunk-local)!",
        )
        _save_to_glb_inputs(
            out_path,
            scene_mesh,
            vertices=scene_mesh.vertices,
            voxel_size=scene_mesh.voxel_size,
            origin=[scene_mesh.origin[i].item() for i in range(3)],
            label="chunk-local ",
        )

        # Chunk-local "world": chunk 0 sits at the origin and the cube has unit
        # side length, so chunked_to_glb.py can consume this directly. The
        # generated scene.glb will be in chunk-local coords (matching gt.glb).
        # Lift to true world later via M_chunk_to_original if needed.
        chunk_inputs = {
            "chunk_centers_world": torch.zeros(len(sel.chunk_indices), 3, dtype=torch.float32),
            "chunk_size_world": 1.0,
            "chunk_indices": list(sel.chunk_indices),
            "M_chunk_to_original": m_c2o[0].detach().cpu(),
        }
        torch.save(chunk_inputs, out_path / "chunk_inputs.pt")
        print(f"[chunked] saved chunk metadata to {out_path / 'chunk_inputs.pt'}")
    else:
        # Joint frame = chunker's chunk-0 local frame, so m_c2o[0] lifts it to world.
        chunk_size = m_c2o[0][0, 0].item()
        chunk_center0 = m_c2o[0][:3, 3].to(scene_mesh.vertices.device, dtype=scene_mesh.vertices.dtype)
        _save_plys(
            out_path,
            scene_mesh,
            coords_list,
            coords_resolution,
            sel.chunk_indices,
            mesh_transform=m_c2o[0],
            coords_transform=lambda i: m_c2o[i],
            label="\n PLY saved!",
        )

        # ── Save inputs for chunked GLB conversion (testing harness) ──
        _save_to_glb_inputs(
            out_path,
            scene_mesh,
            vertices=scene_mesh.vertices * chunk_size + chunk_center0,
            voxel_size=scene_mesh.voxel_size * chunk_size,
            origin=[scene_mesh.origin[i].item() * chunk_size + chunk_center0[i].item() for i in range(3)],
            label="",
        )

        chunk_inputs = {
            "chunk_centers_world": torch.stack([m_c2o[i][:3, 3] for i in sel.chunk_indices]).detach().cpu(),
            "chunk_size_world": chunk_size,
            "chunk_indices": list(sel.chunk_indices),
        }
        torch.save(chunk_inputs, out_path / "chunk_inputs.pt")
        print(f"[chunked] saved chunk metadata to {out_path / 'chunk_inputs.pt'}")


if __name__ == "__main__":
    main()
