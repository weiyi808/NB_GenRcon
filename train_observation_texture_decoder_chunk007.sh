#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
PART_NAME="${PART_NAME:-chunk_007}"
if [[ ! "$PART_NAME" =~ ^chunk_[0-9]{3}$ ]]; then
  printf 'error: PART_NAME must match chunk_[0-9]{3}: %s\n' "$PART_NAME" >&2
  exit 2
fi
PART_INDEX_TEXT="${PART_NAME#chunk_}"
PART_INDEX=$((10#$PART_INDEX_TEXT))
PYTHON="${PYTHON:-python3}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
DRY_RUN="${DRY_RUN:-0}"
SEED="${SEED:-42}"

OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT_DIR/output/2F-DT-part01_zup}"
SCENE_INPUT="${SCENE_INPUT:-}"
SCENE_MODE="${SCENE_MODE:-}"
SS_CKPT="${SS_CKPT:-}"
SHAPE_CKPT="${SHAPE_CKPT:-}"
TEX_CKPT="${TEX_CKPT:-}"
OBSERVATION_CACHE="${OBSERVATION_CACHE:-}"
DECODER_CONFIG="${DECODER_CONFIG:-$ROOT_DIR/configs/scvae/tex_vae_next_dc_f16c32_fp16_ft_512.json}"
RECON_OUTPUT_DIR="${RECON_OUTPUT_DIR:-$OUTPUT_ROOT}"
CACHE_DIR="${CACHE_DIR:-$OUTPUT_ROOT/observation_texture_decoder_cache}"
RAW_CAPTURE_DIR="${RAW_CAPTURE_DIR:-$CACHE_DIR}"
RAW_DECODER_INPUT="$RAW_CAPTURE_DIR/$PART_NAME.decoder_input.pt"
RAW_DECODER_WEIGHTS="$RAW_CAPTURE_DIR/$PART_NAME.decoder.pt"
BUILD_SCENE_DIR="${BUILD_SCENE_DIR:-$OUTPUT_ROOT/scene}"
RESULT_PREFIX="${RESULT_PREFIX:-${RESULT_ROOT:-$ROOT_DIR/results/observation_texture_decoder_$PART_NAME}}"
RESUME="${RESUME:-0}"
CANDIDATE_RUNTIME=""
CANDIDATE_FINGERPRINT=""
LOCK_DIR=""
LOCK_OWNER=""
LOCK_HELD=0

CONFIG="${CONFIG:-$ROOT_DIR/configs/texture_refinement/observation_decoder_injection_512.json}"
RECON_SCRIPT="$ROOT_DIR/reconstruct_scene.py"
BUILD_SCRIPT="$ROOT_DIR/nb_code/build_observation_texture_decoder_cache.py"
VALIDATOR="$ROOT_DIR/nb_code/validate_observation_texture_decoder.py"
TRAIN_SCRIPT="$ROOT_DIR/train.py"

usage() {
  cat <<'EOF'
Usage: train_observation_texture_decoder_chunk007.sh MODE [--resume]

Modes:
  capture    rerun reconstruct_scene.py and capture the chunk_007 decoder input
  build      combine the raw decoder capture with the accepted observation cache
  smoke      run identity, zero-init, and one-backward CUDA validation
  profile    run exactly 200 fresh steps with the trainer profiler
  train      run 2,000 steps, optionally resuming a matching checkpoint
  ablate64   train 2,000 steps with enabled_stages=[64]
  ablate128  train 2,000 steps with enabled_stages=[128,64]
  ablateall  train 2,000 steps with enabled_stages=[256,128,64]
  all        capture -> build -> smoke -> profile -> train

Required environment variables for capture/build:
  SCENE_INPUT SCENE_MODE SS_CKPT SHAPE_CKPT TEX_CKPT OBSERVATION_CACHE

Common overrides: PYTHON, CUDA_VISIBLE_DEVICES, OUTPUT_ROOT, CACHE_DIR,
  RESULT_PREFIX, RECON_OUTPUT_DIR, RAW_CAPTURE_DIR, SEED,
  DRY_RUN=1 (print external commands while still writing runtime configs).
EOF
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 2
}

print_command() {
  printf '[command]'
  printf ' %q' "$@"
  printf '\n'
}

run_command() {
  print_command "$@"
  if [[ "$DRY_RUN" != "1" ]]; then
    "$@"
  fi
}

reject_uri() {
  local value="$1" label="$2"
  if [[ "$value" =~ ^[A-Za-z][A-Za-z0-9+.-]*: ]]; then
    die "$label must be a local path; URI scheme rejected: $value"
  fi
}

assert_no_symlink_chain() {
  local value="$1" label="$2" current
  reject_uri "$value" "$label"
  [[ -n "$value" ]] || die "$label must be non-empty"
  if [[ "$value" == /* ]]; then
    current="$value"
  else
    current="$ROOT_DIR/$value"
  fi
  while [[ "$current" != "/" && "$current" != "." ]]; do
    [[ ! -L "$current" ]] || die "$label must not contain a symlink: $current"
    current="$(dirname -- "$current")"
  done
}

resolve_user_path() {
  local raw="$1" label="$2" candidate resolved
  [[ -n "$raw" ]] || { printf '\n'; return 0; }
  reject_uri "$raw" "$label"
  if [[ "$raw" == /* ]]; then
    candidate="$raw"
  else
    candidate="$ROOT_DIR/$raw"
  fi
  assert_no_symlink_chain "$candidate" "$label"
  resolved="$(realpath -m -- "$candidate")" || die "could not resolve $label: $raw"
  assert_no_symlink_chain "$resolved" "$label"
  printf '%s\n' "$resolved"
}

normalize_paths() {
  OUTPUT_ROOT="$(resolve_user_path "$OUTPUT_ROOT" OUTPUT_ROOT)"
  SCENE_INPUT="$(resolve_user_path "$SCENE_INPUT" SCENE_INPUT)"
  SS_CKPT="$(resolve_user_path "$SS_CKPT" SS_CKPT)"
  SHAPE_CKPT="$(resolve_user_path "$SHAPE_CKPT" SHAPE_CKPT)"
  TEX_CKPT="$(resolve_user_path "$TEX_CKPT" TEX_CKPT)"
  OBSERVATION_CACHE="$(resolve_user_path "$OBSERVATION_CACHE" OBSERVATION_CACHE)"
  DECODER_CONFIG="$(resolve_user_path "$DECODER_CONFIG" DECODER_CONFIG)"
  CONFIG="$(resolve_user_path "$CONFIG" CONFIG)"
  RECON_OUTPUT_DIR="$(resolve_user_path "$RECON_OUTPUT_DIR" RECON_OUTPUT_DIR)"
  CACHE_DIR="$(resolve_user_path "$CACHE_DIR" CACHE_DIR)"
  RAW_CAPTURE_DIR="$(resolve_user_path "$RAW_CAPTURE_DIR" RAW_CAPTURE_DIR)"
  RAW_DECODER_INPUT="$(resolve_user_path "$RAW_DECODER_INPUT" RAW_DECODER_INPUT)"
  RAW_DECODER_WEIGHTS="$(resolve_user_path "$RAW_DECODER_WEIGHTS" RAW_DECODER_WEIGHTS)"
  BUILD_SCENE_DIR="$(resolve_user_path "$BUILD_SCENE_DIR" BUILD_SCENE_DIR)"
  RESULT_PREFIX="$(resolve_user_path "$RESULT_PREFIX" RESULT_PREFIX)"
}

require_file() {
  local value="$1" label="$2"
  assert_no_symlink_chain "$value" "$label"
  [[ -f "$value" ]] || die "$label must be an existing regular file: $value"
}

require_path() {
  local value="$1" label="$2"
  assert_no_symlink_chain "$value" "$label"
  [[ -e "$value" ]] || die "$label must exist: $value"
  [[ -f "$value" || -d "$value" ]] || die "$label must be a regular file or directory: $value"
}

require_dir() {
  local value="$1" label="$2"
  assert_no_symlink_chain "$value" "$label"
  [[ -d "$value" ]] || die "$label must be an existing directory: $value"
}

prepare_output_parent() {
  local value="$1" label="$2" parent
  assert_no_symlink_chain "$value" "$label"
  parent="$(dirname -- "$value")"
  mkdir -p -- "$parent"
}

reserve_fresh_directory() {
  local value="$1" label="$2" parent
  assert_no_symlink_chain "$value" "$label"
  parent="$(dirname -- "$value")"
  assert_no_symlink_chain "$parent" "$label parent"
  mkdir -p -- "$parent"
  if ! mkdir -- "$value" 2>/dev/null; then
    die "$label directory already exists or could not be reserved: $value"
  fi
}

cleanup_candidates() {
  [[ -z "$CANDIDATE_RUNTIME" ]] || rm -f -- "$CANDIDATE_RUNTIME"
  [[ -z "$CANDIDATE_FINGERPRINT" ]] || rm -f -- "$CANDIDATE_FINGERPRINT"
  CANDIDATE_RUNTIME=""
  CANDIDATE_FINGERPRINT=""
}

acquire_launcher_lock() {
  local output_dir="$1" parent owner_path
  LOCK_DIR="${output_dir}.launcher.lock"
  assert_no_symlink_chain "$LOCK_DIR" "launcher lock"
  parent="$(dirname -- "$LOCK_DIR")"
  assert_no_symlink_chain "$parent" "launcher lock parent"
  mkdir -p -- "$parent"
  if ! mkdir -- "$LOCK_DIR" 2>/dev/null; then
    owner_path="$LOCK_DIR/owner"
    if [[ -f "$owner_path" ]]; then
      die "launcher lock already exists: $LOCK_DIR ($(tr '\n' ' ' < "$owner_path"))"
    fi
    die "launcher lock already exists: $LOCK_DIR"
  fi
  LOCK_HELD=1
  LOCK_OWNER="pid=$$ token=$RANDOM"
  if ! printf '%s\n' "$LOCK_OWNER" > "$LOCK_DIR/owner"; then
    rmdir -- "$LOCK_DIR" 2>/dev/null || true
    LOCK_HELD=0
    die "could not write launcher lock owner: $LOCK_DIR"
  fi
}

release_launcher_lock() {
  local owner_path
  [[ "$LOCK_HELD" == "1" ]] || return 0
  owner_path="$LOCK_DIR/owner"
  if [[ -f "$owner_path" ]] && [[ "$(<"$owner_path")" == "$LOCK_OWNER" ]]; then
    rm -f -- "$owner_path"
    rmdir -- "$LOCK_DIR" 2>/dev/null || true
  fi
  LOCK_HELD=0
  LOCK_DIR=""
  LOCK_OWNER=""
}

cleanup_train_transaction() {
  cleanup_candidates
  release_launcher_lock
}

print_runtime_context() {
  local phase="$1" runtime_path="-"
  case "$phase" in
    smoke) runtime_path="${RESULT_PREFIX}_smoke/runtime_config.json" ;;
    profile) runtime_path="${RESULT_PREFIX}_profile/runtime_config.json" ;;
    train) runtime_path="${RESULT_PREFIX}_train/runtime_config.json" ;;
    ablate64) runtime_path="${RESULT_PREFIX}_ablate64/runtime_config.json" ;;
    ablate128) runtime_path="${RESULT_PREFIX}_ablate128/runtime_config.json" ;;
    ablateall) runtime_path="${RESULT_PREFIX}_ablateall/runtime_config.json" ;;
  esac
  printf '[phase] %s\n' "$phase"
  printf '[resolved] scene=%s scene_dir=%s build_scene_dir=%s ss_checkpoint=%s shape_checkpoint=%s texture_flow_checkpoint=%s accepted_observation_cache=%s decoder_config=%s experiment_config=%s\n' \
    "$SCENE_INPUT" "$SCENE_INPUT" "$BUILD_SCENE_DIR" "$SS_CKPT" "$SHAPE_CKPT" "$TEX_CKPT" "$OBSERVATION_CACHE" "$DECODER_CONFIG" "$CONFIG"
  printf '[resolved] raw_capture_dir=%s raw_decoder_input=%s raw_decoder_weights=%s\n' \
    "$RAW_CAPTURE_DIR" "$RAW_DECODER_INPUT" "$RAW_DECODER_WEIGHTS"
  printf '[resolved] output_root=%s output=%s build_scene_dir=%s cache_dir=%s cache=%s results_root=%s results=%s runtime_config=%s\n' \
    "$OUTPUT_ROOT" "$RECON_OUTPUT_DIR" "$BUILD_SCENE_DIR" "$CACHE_DIR" "$CACHE_DIR" "$RESULT_PREFIX" "$RESULT_PREFIX" "$runtime_path"
  printf '[gpu] CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES"
  if command -v nvidia-smi >/dev/null 2>&1; then
    printf '[gpu] name=%s\n' "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"
    printf '[gpu] free_memory_mib=%s\n' "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || true)"
  else
    printf '[gpu] name=unavailable\n[gpu] free_memory_mib=unavailable\n'
  fi
}

require_capture_inputs() {
  [[ -n "$SCENE_INPUT" ]] || die "SCENE_INPUT must be set"
  [[ -n "$SCENE_MODE" ]] || die "SCENE_MODE must be set"
  require_path "$SCENE_INPUT" "SCENE_INPUT"
  require_file "$SS_CKPT" "SS_CKPT"
  require_file "$SHAPE_CKPT" "SHAPE_CKPT"
  require_file "$TEX_CKPT" "TEX_CKPT"
  require_file "$DECODER_CONFIG" "DECODER_CONFIG"
  prepare_output_parent "$RAW_DECODER_INPUT" "RAW_DECODER_INPUT"
  prepare_output_parent "$RAW_DECODER_WEIGHTS" "RAW_DECODER_WEIGHTS"
  prepare_output_parent "$RECON_OUTPUT_DIR" "RECON_OUTPUT_DIR"
}

require_build_inputs() {
  require_file "$RAW_DECODER_INPUT" "RAW_DECODER_INPUT"
  require_file "$RAW_DECODER_WEIGHTS" "RAW_DECODER_WEIGHTS"
  require_file "$OBSERVATION_CACHE" "OBSERVATION_CACHE"
  require_file "$DECODER_CONFIG" "DECODER_CONFIG"
  require_dir "$BUILD_SCENE_DIR" "BUILD_SCENE_DIR"
  prepare_output_parent "$CACHE_DIR/$PART_NAME.metadata.json" "CACHE_DIR"
}

require_verified_bundle() {
  require_dir "$CACHE_DIR" "CACHE_DIR"
  require_file "$CACHE_DIR/$PART_NAME.metadata.json" "verified metadata"
  require_file "$CACHE_DIR/$PART_NAME.decoder_input.pt" "verified decoder input"
  require_file "$CACHE_DIR/$PART_NAME.observation_pyramid.pt" "verified observation pyramid"
  require_file "$CONFIG" "checked-in config"
  print_command env "PYTHONPATH=$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" - "$CACHE_DIR" "$PART_NAME"
  env "PYTHONPATH=$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" - "$CACHE_DIR" "$PART_NAME" <<'PY'
from pathlib import Path
import sys

from genrecon.observation_texture.decoder_cache import load_decoder_observation_bundle

cache_dir, part_name = sys.argv[1:]
decoder, pyramid, metadata = load_decoder_observation_bundle(cache_dir, part_name)
stage_counts = {stage: int(pyramid.stage_coords[stage].shape[0]) for stage in ("256", "128", "64")}
owned = int(decoder.owned_output_mask.sum())
print(f"[verified bundle] part={part_name} stages={stage_counts} owned={owned} "
      f"decoder_sha256={metadata['decoder_input_sha256']} "
      f"pyramid_sha256={metadata['observation_pyramid_sha256']}")
PY
}

write_runtime_config() {
  local output_dir="$1" stages="$2" max_steps="$3"
  CANDIDATE_RUNTIME="$output_dir/.runtime_config.candidate.$$.$RANDOM.json"
  CANDIDATE_FINGERPRINT="$output_dir/.runtime_fingerprint.candidate.$$.$RANDOM.json"
  prepare_output_parent "$output_dir" "runtime config parent"
  print_command "$PYTHON" - "$CONFIG" "$CACHE_DIR/$PART_NAME.metadata.json" "$CANDIDATE_RUNTIME" "$CANDIDATE_FINGERPRINT" "$stages" "$SEED" "$max_steps"
  if ! "$PYTHON" - "$CONFIG" "$CACHE_DIR/$PART_NAME.metadata.json" "$CANDIDATE_RUNTIME" "$CANDIDATE_FINGERPRINT" "$stages" "$SEED" "$max_steps" <<'PY'
import copy
import hashlib
import json
import os
import stat
import sys
import uuid
from pathlib import Path

checked, metadata_path, runtime_path, fingerprint_path, stages_text, seed, max_steps = sys.argv[1:]

def regular_absolute(raw, label):
    if not isinstance(raw, str) or not raw or "://" in raw:
        raise SystemExit(f"{label} must be a local path")
    path = Path(raw)
    if not path.is_absolute():
        raise SystemExit(f"{label} must be absolute")
    current = path
    while current != current.parent:
        if current.is_symlink():
            raise SystemExit(f"{label} must not contain a symlink: {current}")
        current = current.parent
    if path.is_symlink() or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise SystemExit(f"{label} must be an existing regular file: {path}")
    return path

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def atomic_json(path, value):
    path = Path(path)
    if path.is_symlink():
        raise SystemExit(f"destination must not be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

with Path(checked).open("r", encoding="utf-8") as stream:
    config = json.load(stream)
with Path(metadata_path).open("r", encoding="utf-8") as stream:
    metadata = json.load(stream)
args = config["models"]["model"]["args"]
checkpoint = regular_absolute(metadata.get("decoder_checkpoint_path"), "decoder_checkpoint_path")
checkpoint_digest = metadata.get("decoder_checkpoint_sha256")
if checkpoint_digest != sha256(checkpoint):
    raise SystemExit("decoder checkpoint digest does not match verified metadata")
decoder_config = regular_absolute(metadata.get("decoder_config_path"), "decoder_config_path")
decoder_config_digest = metadata.get("decoder_config_sha256")
if decoder_config_digest != sha256(decoder_config):
    raise SystemExit("decoder config digest does not match verified metadata")
stages = [int(value) for value in stages_text.split(",") if value]
if stages not in ([64], [128, 64], [256, 128, 64]):
    raise SystemExit(f"invalid enabled stages: {stages}")
runtime = copy.deepcopy(config)
runtime_args = runtime["models"]["model"]["args"]
runtime_args["decoder_checkpoint"] = str(checkpoint)
runtime_args["decoder_checkpoint_sha256"] = checkpoint_digest
runtime_args["enabled_stages"] = stages
try:
    seed_value = int(seed)
except ValueError as exc:
    raise SystemExit("seed must be a non-negative integer") from exc
if not seed.isdigit() or seed_value < 0:
    raise SystemExit("seed must be a non-negative integer")
runtime["seed"] = seed_value
fingerprint = {
    "part_name": metadata.get("part_name"),
    "decoder_input_sha256": metadata.get("decoder_input_sha256"),
    "observation_pyramid_sha256": metadata.get("observation_pyramid_sha256"),
    "decoder_checkpoint_sha256": checkpoint_digest,
    "decoder_config_sha256": decoder_config_digest,
    "config_sha256": sha256(Path(checked)),
    "enabled_stages": stages,
    "seed": seed_value,
    "max_steps": int(max_steps),
}
runtime["launcher_fingerprint"] = fingerprint
atomic_json(runtime_path, runtime)
fingerprint["runtime_config_sha256"] = sha256(Path(runtime_path))
atomic_json(fingerprint_path, fingerprint)
PY
  then
    cleanup_candidates
    return 1
  fi
}

run_capture() {
  print_runtime_context capture
  require_capture_inputs
  run_command env "PYTHONHASHSEED=$SEED" "$PYTHON" "$RECON_SCRIPT" \
    --mode "$SCENE_MODE" \
    --path "$SCENE_INPUT" \
    --output_path "$RECON_OUTPUT_DIR" \
    --ss_ckpt "$SS_CKPT" \
    --shape_ckpt "$SHAPE_CKPT" \
    --tex_ckpt "$TEX_CKPT" \
    --pipeline 512 \
    --capture_texture_decoder_chunk "$PART_INDEX" \
    --texture_decoder_cache_path "$RAW_DECODER_INPUT" \
    --texture_decoder_weights_path "$RAW_DECODER_WEIGHTS" \
    --texture_decoder_config "$DECODER_CONFIG" \
    --seed "$SEED" \
    --save_imgs
}

run_build() {
  print_runtime_context build
  require_build_inputs
  run_command "$PYTHON" "$BUILD_SCRIPT" \
    --decoder-input "$RAW_DECODER_INPUT" \
    --observation-cache "$OBSERVATION_CACHE" \
    --output-dir "$CACHE_DIR" \
    --part-name "$PART_NAME" \
    --scene-dir "$BUILD_SCENE_DIR" \
    --tex-checkpoint "$RAW_DECODER_WEIGHTS" \
    --decoder-config "$DECODER_CONFIG"
}

run_smoke() {
  print_runtime_context smoke
  require_verified_bundle
  local output_dir="${RESULT_PREFIX}_smoke"
  prepare_output_parent "$output_dir/smoke.json" "smoke output"
  acquire_launcher_lock "$output_dir"
  trap cleanup_train_transaction EXIT
  write_runtime_config "$output_dir" "256,128,64" 1
  publish_runtime_and_fingerprint "$output_dir"
  [[ -f "$output_dir/runtime_config.json" && -f "$output_dir/runtime_fingerprints.json" ]] \
    || die "published smoke runtime transaction is incomplete"
  run_command env "PYTHONHASHSEED=$SEED" "$PYTHON" "$VALIDATOR" \
    --config "$output_dir/runtime_config.json" \
    --cache-dir "$CACHE_DIR" \
    --part-name "$PART_NAME" \
    --output "$output_dir/smoke.json" \
    --device cuda
  cleanup_train_transaction
  trap - EXIT
}

run_profile() {
  print_runtime_context profile
  require_verified_bundle
  local output_dir="${RESULT_PREFIX}_profile"
  reserve_fresh_directory "$output_dir" "profile output"
  write_runtime_config "$output_dir" "256,128,64" 200
  publish_runtime_and_fingerprint "$output_dir"
  [[ -f "$output_dir/runtime_config.json" && -f "$output_dir/runtime_fingerprints.json" ]] \
    || die "published profile runtime transaction is incomplete"
  run_command env "PYTHONHASHSEED=$SEED" "$PYTHON" "$TRAIN_SCRIPT" \
    --config "$output_dir/runtime_config.json" \
    --output_dir "$output_dir" \
    --load_dir "$output_dir" \
    --ckpt none \
    --data_dir "$CACHE_DIR" \
    --profile \
    --max_steps 200 \
    --num_gpus 1 \
    --auto_retry 0
  cleanup_candidates
}

checkpoint_status() {
  local runtime_config="$1" output_dir="$2" raw status_line has_any complete_step
  print_command env "PYTHONPATH=$PYTHONPATH" "$PYTHON" - "$runtime_config" "$output_dir"
  if ! raw="$(env "PYTHONPATH=$PYTHONPATH" "$PYTHON" - "$runtime_config" "$output_dir" 2>&1 <<'PY'
import json
import sys

from train import checkpoint_inventory

runtime_config, output_dir = sys.argv[1:]
with open(runtime_config, "r", encoding="utf-8") as stream:
    config = json.load(stream)
inventory = checkpoint_inventory(config, output_dir)
complete = max(inventory["complete_steps"]) if inventory["complete_steps"] else -1
print(f"__CHECKPOINT_STATUS__ {int(inventory['has_any'])} {complete}")
PY
)"; then
    die "checkpoint inspection failed: $raw"
  fi
  status_line="$(printf '%s\n' "$raw" | awk '/^__CHECKPOINT_STATUS__/ { line=$0 } END { print line }')"
  [[ -n "$status_line" ]] || die "could not inspect checkpoint completeness: $raw"
  read -r _ has_any complete_step <<< "$status_line"
  CHECKPOINT_HAS_ANY="$has_any"
  CHECKPOINT_COMPLETE_STEP="$complete_step"
}

rollback_runtime_publish() {
  local failed=0
  ROLLBACK_UNRESTORED=""
  if [[ "$PUBLISH_HAD_RUNTIME" == "1" ]]; then
    if [[ "${DECODER_LAUNCHER_TEST_FAIL_ROLLBACK_RUNTIME:-0}" == "1" ]] \
      || ! mv -- "$PUBLISH_RUNTIME_BACKUP" "$PUBLISH_RUNTIME"; then
      failed=1
      ROLLBACK_UNRESTORED="$ROLLBACK_UNRESTORED $PUBLISH_RUNTIME_BACKUP"
    fi
  else
    if ! rm -f -- "$PUBLISH_RUNTIME"; then
      failed=1
      ROLLBACK_UNRESTORED="$ROLLBACK_UNRESTORED $PUBLISH_RUNTIME"
    fi
  fi
  if [[ "$PUBLISH_HAD_FINGERPRINT" == "1" ]]; then
    if [[ "${DECODER_LAUNCHER_TEST_FAIL_ROLLBACK_FINGERPRINT:-0}" == "1" ]] \
      || ! mv -- "$PUBLISH_FINGERPRINT_BACKUP" "$PUBLISH_FINGERPRINT"; then
      failed=1
      ROLLBACK_UNRESTORED="$ROLLBACK_UNRESTORED $PUBLISH_FINGERPRINT_BACKUP"
    fi
  else
    if ! rm -f -- "$PUBLISH_FINGERPRINT"; then
      failed=1
      ROLLBACK_UNRESTORED="$ROLLBACK_UNRESTORED $PUBLISH_FINGERPRINT"
    fi
  fi
  if [[ "$failed" == "1" ]]; then
    # Never leave a formal pair that could mix a new runtime with an old audit record.
    rm -f -- "$PUBLISH_RUNTIME" "$PUBLISH_FINGERPRINT" 2>/dev/null || true
    printf 'error: rollback incomplete; preserved backups:%s\n' "$ROLLBACK_UNRESTORED" >&2
    return 1
  fi
  return 0
}

publish_runtime_and_fingerprint() {
  local output_dir="$1"
  PUBLISH_RUNTIME="$output_dir/runtime_config.json"
  PUBLISH_FINGERPRINT="$output_dir/runtime_fingerprints.json"
  PUBLISH_RUNTIME_BACKUP="$output_dir/.runtime_config.json.bak.$$"
  PUBLISH_FINGERPRINT_BACKUP="$output_dir/.runtime_fingerprints.json.bak.$$"
  PUBLISH_HAD_RUNTIME=0
  PUBLISH_HAD_FINGERPRINT=0

  for destination in "$PUBLISH_RUNTIME" "$PUBLISH_FINGERPRINT"; do
    if [[ -L "$destination" || ( -e "$destination" && ! -f "$destination" ) ]]; then
      cleanup_candidates
      die "publish destination must be an existing regular file or absent: $destination"
    fi
  done
  [[ -f "$CANDIDATE_RUNTIME" ]] || { cleanup_candidates; die "runtime candidate is missing"; }
  [[ -f "$CANDIDATE_FINGERPRINT" ]] || { cleanup_candidates; die "fingerprint candidate is missing"; }

  if [[ -f "$PUBLISH_RUNTIME" ]]; then
    if ! cp -- "$PUBLISH_RUNTIME" "$PUBLISH_RUNTIME_BACKUP"; then
      cleanup_candidates
      die "could not back up runtime config: $PUBLISH_RUNTIME"
    fi
    PUBLISH_HAD_RUNTIME=1
  fi
  if [[ -f "$PUBLISH_FINGERPRINT" ]]; then
    if ! cp -- "$PUBLISH_FINGERPRINT" "$PUBLISH_FINGERPRINT_BACKUP"; then
      rm -f -- "$PUBLISH_RUNTIME_BACKUP"
      cleanup_candidates
      die "could not back up fingerprint: $PUBLISH_FINGERPRINT"
    fi
    PUBLISH_HAD_FINGERPRINT=1
  fi

  if ! mv -- "$CANDIDATE_RUNTIME" "$PUBLISH_RUNTIME"; then
    rm -f -- "$PUBLISH_RUNTIME_BACKUP" "$PUBLISH_FINGERPRINT_BACKUP"
    cleanup_candidates
    die "could not publish runtime config: $PUBLISH_RUNTIME"
  fi
  if [[ "${DECODER_LAUNCHER_TEST_FAIL_FINGERPRINT_PUBLISH:-0}" == "1" ]]; then
    if ! rollback_runtime_publish; then
      cleanup_candidates
      die "fingerprint publication failed; rollback incomplete: $ROLLBACK_UNRESTORED"
    fi
    rm -f -- "$PUBLISH_RUNTIME_BACKUP" "$PUBLISH_FINGERPRINT_BACKUP"
    cleanup_candidates
    die "fingerprint publication failed (test injection)"
  fi
  if ! mv -- "$CANDIDATE_FINGERPRINT" "$PUBLISH_FINGERPRINT"; then
    if ! rollback_runtime_publish; then
      cleanup_candidates
      die "could not publish fingerprint; rollback incomplete: $ROLLBACK_UNRESTORED"
    fi
    rm -f -- "$PUBLISH_RUNTIME_BACKUP" "$PUBLISH_FINGERPRINT_BACKUP"
    cleanup_candidates
    die "could not publish fingerprint: $PUBLISH_FINGERPRINT"
  fi
  rm -f -- "$PUBLISH_RUNTIME_BACKUP" "$PUBLISH_FINGERPRINT_BACKUP"
  CANDIDATE_RUNTIME=""
  CANDIDATE_FINGERPRINT=""
}

run_train_variant() {
  local label="$1" stages="$2" output_dir="${RESULT_PREFIX}_$1"
  print_runtime_context "$label"
  require_verified_bundle
  prepare_output_parent "$output_dir" "$label output parent"
  acquire_launcher_lock "$output_dir"
  trap cleanup_train_transaction EXIT
  if [[ "${DECODER_LAUNCHER_TEST_HOLD_LOCK_SECS:-0}" != "0" ]]; then
    sleep -- "${DECODER_LAUNCHER_TEST_HOLD_LOCK_SECS}"
  fi
  write_runtime_config "$output_dir" "$stages" 2000
  checkpoint_status "$CANDIDATE_RUNTIME" "$output_dir"
  if [[ "$RESUME" == "1" ]]; then
    if [[ "$CHECKPOINT_COMPLETE_STEP" == "-1" ]]; then
      cleanup_candidates
      die "resume requested but no complete checkpoint exists in $output_dir"
    fi
    if [[ ! -f "$output_dir/runtime_fingerprints.json" ]]; then
      cleanup_candidates
      die "resume refused: checkpoint metadata fingerprints are missing"
    fi
    if ! cmp -s "$output_dir/runtime_fingerprints.json" "$CANDIDATE_FINGERPRINT"; then
      cleanup_candidates
      die "resume refused: checkpoint metadata fingerprints do not match"
    fi
  else
    if [[ "$CHECKPOINT_HAS_ANY" != "0" ]]; then
      cleanup_candidates
      die "checkpoints already exist; rerun with --resume after fingerprint verification"
    fi
  fi
  publish_runtime_and_fingerprint "$output_dir"
  local checkpoint_mode=none
  [[ "$RESUME" == "1" ]] && checkpoint_mode=latest
  run_command env "PYTHONHASHSEED=$SEED" "$PYTHON" "$TRAIN_SCRIPT" \
    --config "$output_dir/runtime_config.json" --output_dir "$output_dir" --load_dir "$output_dir" \
    --ckpt "$checkpoint_mode" --data_dir "$CACHE_DIR" --max_steps 2000 --num_gpus 1 --auto_retry 0
  cleanup_train_transaction
  trap - EXIT
}

run_mode() {
  case "$1" in
    capture) run_capture ;;
    build) run_build ;;
    smoke) run_smoke ;;
    profile) run_profile ;;
    train) run_train_variant train "256,128,64" ;;
    ablate64) run_train_variant ablate64 "64" ;;
    ablate128) run_train_variant ablate128 "128,64" ;;
    ablateall) run_train_variant ablateall "256,128,64" ;;
    all)
      run_capture
      run_build
      run_smoke
      run_profile
      run_train_variant train "256,128,64"
      ;;
    *) die "invalid mode '$1' (expected capture, build, smoke, profile, train, ablate64, ablate128, ablateall, or all)" ;;
  esac
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" || $# -eq 0 ]]; then
  usage
  [[ $# -gt 0 ]] || exit 2
  exit 0
fi

MODE="$1"
shift
while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume) RESUME=1 ;;
    --dry-run) DRY_RUN=1 ;;
    *) die "unknown option '$1'" ;;
  esac
  shift
done

case "$MODE" in
  capture|build|smoke|profile|train|ablate64|ablate128|ablateall|all) ;;
  *) die "invalid mode '$MODE'" ;;
esac

[[ "$SEED" =~ ^[0-9]+$ ]] || die "SEED must be an integer in [0, 4294967295]"
SEED_VALUE="$SEED"
while [[ "${#SEED_VALUE}" -gt 1 && "${SEED_VALUE:0:1}" == "0" ]]; do
  SEED_VALUE="${SEED_VALUE:1}"
done
(( "${#SEED_VALUE}" <= 10 )) || die "SEED must be an integer in [0, 4294967295]"
SEED_VALUE=$((10#$SEED_VALUE))
(( SEED_VALUE <= 4294967295 )) || die "SEED must be an integer in [0, 4294967295]"
normalize_paths

run_mode "$MODE"
