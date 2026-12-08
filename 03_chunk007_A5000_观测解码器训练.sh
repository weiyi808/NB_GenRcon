#!/usr/bin/env bash
# 快速开始：本脚本用于训练 chunk_007 的观测纹理解码器。
# 默认命令：bash 03_chunk007_A5000_观测解码器训练.sh
# 示例：STAGES=128,64 MAX_STEPS=1000 GPU_ID=0 bash 03_chunk007_A5000_观测解码器训练.sh
# 示例：MODE=all STAGES=64 bash 03_chunk007_A5000_观测解码器训练.sh
# 使用 --help 查看完整参数、恢复约束和输出说明。
set -euo pipefail

CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

# 职责：输出静态中文使用说明。
# 参数/依赖：无；不验证环境、访问 Python、数据、缓存或锁。
# 输出/副作用：仅写 stdout，不执行环境检查或文件操作。
usage() {
  while IFS= read -r line; do
    printf '%s\n' "$line"
  done <<'EOF'
用法
  bash 03_chunk007_A5000_观测解码器训练.sh
  bash 03_chunk007_A5000_观测解码器训练.sh --help
  仅接受无参数、-h 或 --help。

默认行为
  MODE=train：仅训练，复用 chunk_007 已验证缓存，默认 STAGES=64、MAX_STEPS=200、
  LEARNING_RATE=0.0001、GPU_ID=0，并执行全新训练（RESUME=0）。

运行模式
  MODE=train  仅训练。
  MODE=cache  capture+build，重新捕获并构建缓存。
  MODE=all    重建缓存后训练。

常用命令
  默认训练：bash 03_chunk007_A5000_观测解码器训练.sh
  从 checkpoint 恢复：RESUME=1 bash 03_chunk007_A5000_观测解码器训练.sh
  仅重建缓存：MODE=cache bash 03_chunk007_A5000_观测解码器训练.sh
  重建缓存并训练：MODE=all STAGES=128,64 MAX_STEPS=1000 bash 03_chunk007_A5000_观测解码器训练.sh
  只验证并打印命令：DRY_RUN=1 bash 03_chunk007_A5000_观测解码器训练.sh

重要参数
  STAGES=64|128,64|256,128,64
    启用的解码阶段，默认值为 64。
  MAX_STEPS
    训练最大步数，默认值为 200。
  LEARNING_RATE
    优化器学习率，默认值为 0.0001。
  SAMPLE_INTERVAL
    采样保存间隔，默认值为 50。
  SAVE_INTERVAL
    checkpoint 保存间隔，默认值为 200。
  GPU_ID
    使用的 GPU 编号，默认值为 0。
  PART_NAME=chunk_NNN
    数据分块名称，默认值为 chunk_007。
  RESUME=0|1
    是否从现有完整 checkpoint 恢复，默认值为 0。
  DRY_RUN=0|1
    是否只做验证并打印命令，默认值为 0。

路径参数
  DATA_ROOT             数据根目录。
  OUTPUT_ROOT           输出根目录。
  CACHE_DIR             观测纹理解码器缓存目录。
  OBSERVATION_CACHE     观测纹理缓存文件。
  SCENE_INPUT           场景输入目录。
  SS_CKPT/SHAPE_CKPT/TEX_CKPT
                        结构、形状和纹理 checkpoint 路径。
  DECODER_CONFIG        capture 使用的固定纹理解码器配置。
  CONFIG_TEMPLATE       训练 runtime 配置模板。
  BASE_LAUNCHER         capture/build 使用的基础 launcher。
  TRAIN_SCRIPT          训练入口脚本。
  RESULT_DIR            结果目录，默认名包含 part 和 stages。
  RUNTIME_CONFIG        runtime_config.json 路径，必须为 result 目录的直接子文件。
  PYTHON                Python 可执行文件或命令。

输出与恢复
  RESULT_DIR 下包含 runtime_config.json、ckpts 和 samples。
  RESUME=1 只接受完整 checkpoint；现有 launcher_fingerprint 必须同时匹配缓存、
  配置、阶段和学习率，校验不通过时拒绝恢复。

锁与失败恢复
  缓存使用 CACHE_DIR.launcher.lock，训练使用 RESULT_DIR.launcher.lock。
  只释放本次进程自身持有的锁；处理 stale lock 前先确认没有对应进程。
  训练失败时 runtime 配置自动回滚；回滚失败会在 stderr 给出手动备份路径。

DRY_RUN 说明
  DRY_RUN=1 不写持久结果、不获取锁。普通 dry-run 仅验证 metadata/manifest；
  RESUME=1 dry-run 仍会完整检查 checkpoint 和恢复指纹。
EOF
}

if (( $# > 0 )); then
  case "$1" in
    -h|--help)
      if (( $# > 1 )); then
        printf 'error: --help does not accept additional arguments\n' >&2
        exit 2
      fi
      usage
      exit 0
      ;;
    *)
      printf 'error: unknown argument: %s; run --help for usage\n' "$1" >&2
      exit 2
      ;;
  esac
fi

DATA_ROOT="${DATA_ROOT:-/media/b/workspace/projects/vision/GenRecon}"
MODE="${MODE:-train}"
STAGES="${STAGES:-64}"
MAX_STEPS="${MAX_STEPS:-200}"
LEARNING_RATE="${LEARNING_RATE:-0.0001}"
RESUME="${RESUME:-0}"
GPU_ID="${GPU_ID:-0}"
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-50}"
SAVE_INTERVAL="${SAVE_INTERVAL:-200}"
DRY_RUN="${DRY_RUN:-0}"
PART_NAME="${PART_NAME:-chunk_007}"
PYTHON="${PYTHON:-/media/b/E28291088290E279/condadata/envs/genrecon/bin/python}"

SCENE_MODE="${SCENE_MODE:-Iphone}"

# 职责：输出统一错误并以错误码 2 终止当前脚本。
# 参数/依赖：所有参数组成错误正文。
# 输出/副作用：写 stderr 并退出 2。
die() {
  printf 'error: %s\n' "$*" >&2
  exit 2
}

# 职责：拒绝 URL/URI 风格值，保证后续只处理本地路径。
# 参数/依赖：$1 为值，$2 为参数名；失败时调用 die。
reject_uri() {
  local value="$1" label="$2"
  if [[ "$value" =~ ^[A-Za-z][A-Za-z0-9+.-]*: ]]; then
    die "$label must be a local path: $value"
  fi
}

# 职责：检查路径及其祖先不包含符号链接。
# 参数/依赖：$1 为绝对或相对路径，$2 为参数名，依赖 CODE_ROOT。
# 安全边界：相对路径按 CODE_ROOT 解释；拒绝空值、URI 和任意 symlink 链。
assert_no_symlink_chain() {
  local value="$1" label="$2" current
  reject_uri "$value" "$label"
  [[ -n "$value" ]] || die "$label must be non-empty"
  if [[ "$value" == /* ]]; then
    current="$value"
  else
    current="$CODE_ROOT/$value"
  fi
  while [[ "$current" != "/" && "$current" != "." ]]; do
    [[ ! -L "$current" ]] || die "$label must not contain a symlink: $current"
    current="$(dirname -- "$current")"
  done
}

# 职责：把用户路径解析为不含 symlink 的绝对词法路径。
# 参数/依赖：$1 为原值，$2 为参数名，依赖 CODE_ROOT 和 realpath。
# 输出/副作用：stdout 输出规范路径，不创建目标。
resolve_user_path() {
  local raw="$1" label="$2" candidate resolved
  [[ -n "$raw" ]] || die "$label must be non-empty"
  reject_uri "$raw" "$label"
  if [[ "$raw" == /* ]]; then
    candidate="$raw"
  else
    candidate="$CODE_ROOT/$raw"
  fi
  assert_no_symlink_chain "$candidate" "$label"
  resolved="$(realpath -m -- "$candidate")" || die "could not resolve $label: $raw"
  assert_no_symlink_chain "$resolved" "$label"
  printf '%s\n' "$resolved"
}

# 职责：解析带斜杠的 PYTHON，并验证最终目标是可执行普通文件。
# 参数/依赖：$1 为 Python 路径，依赖 CODE_ROOT 和 realpath。
# 输出/副作用：stdout 输出最终绝对路径。
# 安全边界：父路径和最终目标均不得含 symlink。
resolve_python_path() {
  local raw="$1" candidate parent resolved
  [[ -n "$raw" ]] || die "PYTHON must be non-empty"
  reject_uri "$raw" PYTHON
  if [[ "$raw" == /* ]]; then
    candidate="$raw"
  else
    candidate="$CODE_ROOT/$raw"
  fi
  parent="$(dirname -- "$candidate")"
  assert_no_symlink_chain "$parent" "PYTHON parent"
  if ! resolved="$(realpath -e -- "$candidate")"; then
    die "PYTHON must resolve to an existing regular executable file: $raw"
  fi
  assert_no_symlink_chain "$resolved" "resolved PYTHON"
  if [[ ! -f "$resolved" || ! -x "$resolved" ]]; then
    die "PYTHON must resolve to an existing regular executable file: $raw"
  fi
  printf '%s\n' "$resolved"
}

# 职责：规范化全局路径并派生阶段专属结果路径。
# 参数/依赖：依赖顶部环境变量、PART_NAME 和 CODE_ROOT。
# 输出/副作用：更新全局路径变量，不创建文件。
# 安全边界：RUNTIME_CONFIG 必须是 RESULT_DIR 的直接子文件。
normalize_paths() {
  DATA_ROOT="$(resolve_user_path "$DATA_ROOT" DATA_ROOT)"
  OUTPUT_ROOT="$(resolve_user_path "${OUTPUT_ROOT:-$DATA_ROOT/output/2F-DT-part01_zup}" OUTPUT_ROOT)"
  CACHE_DIR="$(resolve_user_path "${CACHE_DIR:-$OUTPUT_ROOT/observation_texture_decoder_cache}" CACHE_DIR)"
  OBSERVATION_CACHE="$(resolve_user_path "${OBSERVATION_CACHE:-$OUTPUT_ROOT/observation_texture_cache/${PART_NAME}_nearest4.pt}" OBSERVATION_CACHE)"
  SCENE_INPUT="$(resolve_user_path "${SCENE_INPUT:-$DATA_ROOT/testdata/2F-DT-part01_zup}" SCENE_INPUT)"
  SS_CKPT="$(resolve_user_path "${SS_CKPT:-$DATA_ROOT/ckpts/ss/ckpts/sparse_structure.pt}" SS_CKPT)"
  SHAPE_CKPT="$(resolve_user_path "${SHAPE_CKPT:-$DATA_ROOT/ckpts/shape/ckpts/shape_slat.pt}" SHAPE_CKPT)"
  TEX_CKPT="$(resolve_user_path "${TEX_CKPT:-$DATA_ROOT/ckpts/tex/ckpts/texture_slat.pt}" TEX_CKPT)"
  DECODER_CONFIG="$(resolve_user_path "${DECODER_CONFIG:-$CODE_ROOT/configs/scvae/tex_vae_trellis2_capture_quick.json}" DECODER_CONFIG)"
  CONFIG_TEMPLATE="$(resolve_user_path "${CONFIG_TEMPLATE:-$CODE_ROOT/configs/texture_refinement/observation_decoder_injection_a5000.json}" CONFIG_TEMPLATE)"
  BASE_LAUNCHER="$(resolve_user_path "${BASE_LAUNCHER:-$CODE_ROOT/train_observation_texture_decoder_chunk007.sh}" BASE_LAUNCHER)"
  TRAIN_SCRIPT="$(resolve_user_path "${TRAIN_SCRIPT:-$CODE_ROOT/train.py}" TRAIN_SCRIPT)"
  STAGE_TAG="${STAGES//,/_}"
  RESULT_DIR="$(resolve_user_path "${RESULT_DIR:-$DATA_ROOT/results/observation_texture_decoder_${PART_NAME}_a5000_${STAGE_TAG}}" RESULT_DIR)"
  RUNTIME_CONFIG="$(resolve_user_path "${RUNTIME_CONFIG:-$RESULT_DIR/runtime_config.json}" RUNTIME_CONFIG)"
  if [[ "$(dirname -- "$RUNTIME_CONFIG")" != "$RESULT_DIR" ]]; then
    die "RUNTIME_CONFIG must be a direct child of RESULT_DIR: $RUNTIME_CONFIG"
  fi
  if [[ "$PYTHON" == */* ]]; then
    PYTHON="$(resolve_python_path "$PYTHON")"
  else
    reject_uri "$PYTHON" PYTHON
    [[ -n "$PYTHON" ]] || die "PYTHON must be non-empty"
  fi
}

case "$MODE" in
  train|cache|all) ;;
  *) die "invalid MODE=$MODE" ;;
esac

case "$STAGES" in
  64|128,64|256,128,64) ;;
  *) die "invalid STAGES=$STAGES" ;;
esac

case "$RESUME" in
  0|1) ;;
  *) die "RESUME must be 0 or 1" ;;
esac

case "$DRY_RUN" in
  0|1) ;;
  *) die "DRY_RUN must be 0 or 1" ;;
esac

# 职责：验证指定值是大于零的十进制整数。
# 参数/依赖：$1 为参数名，$2 为值；失败时调用 die。
positive_integer() {
  local name="$1" value="$2"
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "$name must be a positive integer"
}

positive_integer MAX_STEPS "$MAX_STEPS"
positive_integer SAMPLE_INTERVAL "$SAMPLE_INTERVAL"
positive_integer SAVE_INTERVAL "$SAVE_INTERVAL"

if [[ ! "$GPU_ID" =~ ^[0-9]+$ ]]; then
  die "GPU_ID must be a nonnegative integer"
fi

if [[ ! "$PART_NAME" =~ ^chunk_[0-9]{3}$ ]]; then
  die "PART_NAME must match chunk_[0-9]{3}"
fi

# 职责：验证学习率语法、有限性和严格正值。
# 参数/依赖：$1 为值，依赖 awk。
# 输出/副作用：仅以返回码报告结果。
valid_learning_rate() {
  local value="$1" normalized mantissa digits
  if [[ ! "$value" =~ ^\+?(([0-9]+(\.[0-9]*)?)|(\.[0-9]+))([eE][+-]?[0-9]+)?$ ]]; then
    return 1
  fi
  normalized="${value#+}"
  mantissa="${normalized%%[eE]*}"
  digits="${mantissa//./}"
  [[ "$digits" =~ [1-9] ]] || return 1
  awk -v value="$value" \
    'BEGIN { number = value + 0; rendered = sprintf("%.17g", number); exit !(number > 0 && rendered !~ /inf|nan/) }'
}

if ! command -v awk >/dev/null 2>&1; then
  die "awk is required for LEARNING_RATE validation"
fi
if ! valid_learning_rate "$LEARNING_RATE"; then
  die "LEARNING_RATE must be finite and positive"
fi
normalize_paths

printf 'mode=%s stages=%s steps=%s lr=%s resume=%s gpu=%s part=%s\n' \
  "$MODE" "$STAGES" "$MAX_STEPS" "$LEARNING_RATE" "$RESUME" "$GPU_ID" "$PART_NAME"
if [[ "$STAGES" != "64" ]]; then
  printf 'warning: stages=%s may exceed the available 24 GB GPU memory\n' "$STAGES" >&2
fi

# 职责：以 shell 可读的安全转义形式打印命令。
# 参数/依赖：全部参数构成命令 argv。
# 输出/副作用：仅写 stdout。
print_command() {
  printf '[command]'
  printf ' %q' "$@"
  printf '\n'
}

# 职责：统一打印命令，并在非 DRY_RUN 时执行。
# 参数/依赖：全部参数构成命令 argv，依赖 DRY_RUN。
# 输出/副作用：可能启动子进程；DRY_RUN=1 时不执行。
run_command() {
  print_command "$@"
  if [[ "$DRY_RUN" != "1" ]]; then
    "$@"
  fi
}

# 职责：按 capture、build 顺序生成当前 PART_NAME 的验证缓存。
# 参数/依赖：依赖场景、checkpoint、解码器配置和 BASE_LAUNCHER 全局路径。
# 输出/副作用：非 dry-run 时持有 CACHE_DIR 锁并调用两个子进程。
# 安全边界：遵守本 wrapper 锁协议的缓存生成与训练读取互斥。
run_cache() {
  local -a capture_command build_command
  if [[ "$DRY_RUN" != "1" ]]; then
    acquire_cache_lock
  fi
  capture_command=(
    env
    "PYTHON=$PYTHON"
    "CUDA_VISIBLE_DEVICES=$GPU_ID"
    "DRY_RUN=$DRY_RUN"
    "PART_NAME=$PART_NAME"
    "OUTPUT_ROOT=$OUTPUT_ROOT"
    "CACHE_DIR=$CACHE_DIR"
    "SCENE_INPUT=$SCENE_INPUT"
    "SCENE_MODE=$SCENE_MODE"
    "SS_CKPT=$SS_CKPT"
    "SHAPE_CKPT=$SHAPE_CKPT"
    "TEX_CKPT=$TEX_CKPT"
    "DECODER_CONFIG=$DECODER_CONFIG"
    "OBSERVATION_CACHE=$OBSERVATION_CACHE"
    "$BASE_LAUNCHER"
    capture
  )
  build_command=(
    env
    "PYTHON=$PYTHON"
    "CUDA_VISIBLE_DEVICES=$GPU_ID"
    "DRY_RUN=$DRY_RUN"
    "PART_NAME=$PART_NAME"
    "OUTPUT_ROOT=$OUTPUT_ROOT"
    "CACHE_DIR=$CACHE_DIR"
    "DECODER_CONFIG=$DECODER_CONFIG"
    "OBSERVATION_CACHE=$OBSERVATION_CACHE"
    "$BASE_LAUNCHER"
    build
  )
  run_command "${capture_command[@]}"
  run_command "${build_command[@]}"
}

# 职责：从模板和缓存 metadata 生成绑定指纹的训练配置候选。
# 参数/依赖：$1 为候选输出路径，依赖 CONFIG_TEMPLATE、CACHE_DIR 和训练参数。
# 输出/副作用：Python 原子写入候选 JSON。
# 安全边界：校验 metadata/外部文件 SHA-256、类型和模板结构。
write_runtime_config() {
  local runtime_path="$1" metadata_path="$CACHE_DIR/$PART_NAME.metadata.json"
  print_command "$PYTHON" - "$CONFIG_TEMPLATE" "$metadata_path" "$runtime_path" \
    "$PART_NAME" "$STAGES" "$MAX_STEPS" "$LEARNING_RATE" "$SAMPLE_INTERVAL" "$SAVE_INTERVAL"
  "$PYTHON" - "$CONFIG_TEMPLATE" "$metadata_path" "$runtime_path" \
    "$PART_NAME" "$STAGES" "$MAX_STEPS" "$LEARNING_RATE" "$SAMPLE_INTERVAL" "$SAVE_INTERVAL" <<'PY'
import copy
import hashlib
import json
import math
import os
import re
import stat
import sys
import uuid
from pathlib import Path


template_path, metadata_path, runtime_path, part_name, stages_text, max_steps, learning_rate, sample_interval, save_interval = sys.argv[1:]


def fail(message):
    raise SystemExit(f"runtime config error: {message}")


def no_symlink_chain(path, label):
    path = Path(path)
    current = path
    while current != current.parent:
        if current.is_symlink():
            fail(f"{label} must not contain a symlink: {current}")
        current = current.parent
    return path


def load_json(path, label):
    path = no_symlink_chain(path, label)
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            return json.load(
                stream,
                parse_constant=lambda value: fail(
                    f"{label} contains invalid JSON constant {value}"
                ),
            )
    except FileNotFoundError:
        fail(f"{label} is missing: {path}")
    except json.JSONDecodeError as exc:
        fail(f"{label} is malformed JSON: {exc}")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_external(metadata, path_key, digest_key):
    raw_path = metadata.get(path_key)
    digest = metadata.get(digest_key)
    if type(raw_path) is not str or not Path(raw_path).is_absolute():
        fail(f"metadata {path_key} must be an absolute path")
    if type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        fail(f"metadata {digest_key} must be a lowercase SHA-256 digest")
    path = no_symlink_chain(raw_path, f"metadata {path_key}")
    try:
        mode = path.stat().st_mode
    except OSError as exc:
        fail(f"metadata {path_key} cannot be read: {exc}")
    if path.is_symlink() or not stat.S_ISREG(mode):
        fail(f"metadata {path_key} must name a regular file")
    actual = sha256(path)
    if actual != digest:
        fail(f"{path_key} digest does not match metadata")
    return str(path), digest


template = load_json(template_path, "config template")
metadata = load_json(metadata_path, "cache metadata")
if not isinstance(metadata, dict):
    fail("cache metadata must be an object")
if metadata.get("part_name") != part_name:
    fail(f"metadata part_name does not match {part_name}")
for key in (
    "schema_version",
    "decoder_input_file",
    "decoder_input_sha256",
    "observation_pyramid_file",
    "observation_pyramid_sha256",
    "source_digests",
):
    if key not in metadata:
        fail(f"metadata is missing required field {key}")
if not isinstance(metadata["source_digests"], dict):
    fail("metadata source_digests must be an object")
checkpoint_path, checkpoint_digest = verified_external(
    metadata, "decoder_checkpoint_path", "decoder_checkpoint_sha256"
)
decoder_config_path, decoder_config_digest = verified_external(
    metadata, "decoder_config_path", "decoder_config_sha256"
)

try:
    stages = [int(value) for value in stages_text.split(",")]
    max_steps_value = int(max_steps)
    sample_interval_value = int(sample_interval)
    save_interval_value = int(save_interval)
    learning_rate_value = float(learning_rate)
except ValueError as exc:
    fail(f"numeric runtime value is invalid: {exc}")
if stages not in ([64], [128, 64], [256, 128, 64]):
    fail(f"invalid enabled stages: {stages}")
if max_steps_value <= 0 or sample_interval_value <= 0 or save_interval_value <= 0:
    fail("steps and intervals must be positive")
if not math.isfinite(learning_rate_value) or learning_rate_value <= 0:
    fail("learning rate must be finite and positive")

if not isinstance(template, dict):
    fail("config template must be an object")
runtime = copy.deepcopy(template)
try:
    model_args = runtime["models"]["model"]["args"]
    dataset = runtime["dataset"]
    trainer_args = runtime["trainer"]["args"]
    optimizer_args = trainer_args["optimizer"]["args"]
except (KeyError, TypeError) as exc:
    fail(f"config template structure is incomplete: {exc}")
if (
    dataset.get("name") != "ObservationTextureDecoderCacheDataset"
    or not isinstance(dataset.get("args"), dict)
):
    fail("dataset must use ObservationTextureDecoderCacheDataset with an args object")
dataset["args"]["part_names"] = [part_name]
model_args["decoder_checkpoint"] = checkpoint_path
model_args["decoder_checkpoint_sha256"] = checkpoint_digest
model_args["enabled_stages"] = stages
trainer_args["max_steps"] = max_steps_value
trainer_args["batch_size_per_gpu"] = 1
trainer_args["batch_split"] = 1
trainer_args["num_workers_per_gpu"] = 1
trainer_args["mix_precision_mode"] = None
trainer_args.pop("fp16_mode", None)
optimizer_args["lr"] = learning_rate_value
trainer_args["i_sample"] = sample_interval_value
trainer_args["i_save"] = save_interval_value

runtime["launcher_fingerprint"] = {
    "config_sha256": sha256(Path(template_path)),
    "decoder_checkpoint_sha256": checkpoint_digest,
    "decoder_config_sha256": decoder_config_digest,
    "decoder_input_sha256": metadata["decoder_input_sha256"],
    "enabled_stages": stages,
    "learning_rate": learning_rate_value,
    "observation_pyramid_sha256": metadata["observation_pyramid_sha256"],
    "part_name": part_name,
    "schema_version": metadata["schema_version"],
}

destination = no_symlink_chain(runtime_path, "runtime candidate")
if destination.is_symlink():
    fail(f"runtime candidate must not be a symlink: {destination}")
destination.parent.mkdir(parents=True, exist_ok=True)
temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
try:
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(runtime, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, destination)
finally:
    temporary.unlink(missing_ok=True)
PY
}

# 职责：完整加载所选 part 的 decoder bundle，验证真实训练输入可读。
# 参数/依赖：依赖 CACHE_DIR、PART_NAME、PYTHON 和项目 PYTHONPATH。
# 输出/副作用：启动 Python 子进程；成功时输出缓存摘要。
preflight_cache() {
  local preflight_code
  preflight_code='from genrecon.datasets.observation_texture_decoder_cache import ObservationTextureDecoderCacheDataset
import sys
try:
    part_name = sys.argv[2]
    dataset = ObservationTextureDecoderCacheDataset(sys.argv[1], part_names=[part_name])
    sample = dataset[0]
    if sample["sample_id"] != part_name:
        raise ValueError(f"cache returned {sample['sample_id']} instead of {part_name}")
    print(f"[verified cache] part={part_name} samples={len(dataset)}")
except Exception as exc:
    raise SystemExit(f"verified cache preflight failed: {exc}")
    '
  print_command env "PYTHONPATH=$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -c "$preflight_code" \
    "$CACHE_DIR" "$PART_NAME"
  if ! env "PYTHONPATH=$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -c "$preflight_code" \
    "$CACHE_DIR" "$PART_NAME"; then
    return 1
  fi
}

# 职责：在 dry-run 中检查所选 part 的 metadata 及其引用文件。
# 参数/依赖：依赖 CACHE_DIR、PART_NAME 和 PYTHON。
# 输出/副作用：启动 Python 子进程；不加载缓存 tensor payload，但完整计算 decoder checkpoint/config 的 SHA-256。
preflight_metadata_cache() {
  local preflight_code
  preflight_code='from genrecon.datasets.observation_texture_decoder_cache import ObservationTextureDecoderCacheDataset
import sys
try:
    part_name = sys.argv[2]
    dataset = ObservationTextureDecoderCacheDataset(sys.argv[1], part_names=[part_name])
    expected = f"{part_name}.metadata.json"
    if len(dataset.metadata_paths) != 1 or dataset.metadata_paths[0].name != expected:
        raise ValueError(f"cache does not contain only selected part {part_name}")
except Exception as exc:
    raise SystemExit(f"verified cache metadata preflight failed: {exc}")
print(f"[verified cache metadata] part={sys.argv[2]} samples={len(dataset)}")'
  print_command env "PYTHONPATH=$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -c "$preflight_code" \
    "$CACHE_DIR" "$PART_NAME"
  env "PYTHONPATH=$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -c "$preflight_code" \
    "$CACHE_DIR" "$PART_NAME"
}

CHECKPOINT_MODE=""
# 职责：判定 fresh/latest checkpoint 模式并验证恢复完整性。
# 参数/依赖：$1 为候选 runtime，依赖 RESULT_DIR、RESUME 和 RUNTIME_CONFIG。
# 输出/副作用：更新 CHECKPOINT_MODE；恢复模式完整反序列化最新 checkpoint。
# 安全边界：拒绝 symlink、残缺/损坏 checkpoint 和指纹不匹配。
checkpoint_mode() {
  local runtime_path="$1" inventory_output status_line
  print_command env "PYTHONPATH=$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" - \
    "$runtime_path" "$RESULT_DIR" "$RESUME" "$RUNTIME_CONFIG"
  if ! inventory_output="$(env "PYTHONPATH=$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" - \
    "$runtime_path" "$RESULT_DIR" "$RESUME" "$RUNTIME_CONFIG" 2>&1 <<'PY'
import json
import os
import stat
import sys
from pathlib import Path

import torch

from train import (
    checkpoint_artifact_patterns,
    checkpoint_inventory,
    checkpoint_required_files,
)

runtime_path, result_dir, resume, existing_runtime_path = sys.argv[1:]


def reject_result_symlinks(root):
    root = Path(root)
    if root.is_symlink():
        raise ValueError(f"RESULT_DIR must not be a symlink: {root}")
    if not root.is_dir():
        return
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise ValueError(f"RESULT_DIR contains a symlink: {entry.path}")
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))


def checkpoint_signature(status):
    return (
        status.st_dev,
        status.st_ino,
        status.st_mode,
        status.st_size,
        status.st_mtime_ns,
    )


def validate_latest_checkpoint(config, root, step):
    checkpoint_dir = Path(root) / "ckpts"
    for name in checkpoint_required_files(config, step):
        artifact = checkpoint_dir / name
        try:
            before = artifact.lstat()
        except OSError as exc:
            raise ValueError(f"checkpoint integrity failed for {artifact}: {exc}") from exc
        if (
            artifact.is_symlink()
            or not stat.S_ISREG(before.st_mode)
            or before.st_size <= 0
        ):
            raise ValueError(
                f"checkpoint integrity failed for {artifact}: "
                "artifact must be a nonempty regular non-symlink file"
            )
        try:
            with artifact.open("rb") as stream:
                opened = os.fstat(stream.fileno())
                torch.load(stream, map_location="cpu")
                loaded = os.fstat(stream.fileno())
            after = artifact.lstat()
        except Exception as exc:
            raise ValueError(f"checkpoint integrity failed for {artifact}: {exc}") from exc
        signature = checkpoint_signature(before)
        if any(
            checkpoint_signature(status) != signature
            for status in (opened, loaded, after)
        ):
            raise ValueError(
                f"checkpoint integrity failed for {artifact}: "
                "artifact changed while it was being validated"
            )


try:
    with open(runtime_path, "r", encoding="utf-8") as stream:
        config = json.load(stream)
    if resume == "1":
        reject_result_symlinks(result_dir)
    checkpoint_dir = Path(result_dir) / "ckpts"
    if checkpoint_dir.is_symlink():
        raise ValueError(f"checkpoint directory must not be a symlink: {checkpoint_dir}")
    patterns = checkpoint_artifact_patterns(config)
    if checkpoint_dir.is_dir():
        for entry in checkpoint_dir.iterdir():
            if entry.is_symlink() and any(pattern.fullmatch(entry.name) for pattern in patterns):
                raise ValueError(f"checkpoint artifact must not be a symlink: {entry}")
    inventory = checkpoint_inventory(config, result_dir)
except Exception as exc:
    raise SystemExit(f"checkpoint inventory failed: {exc}")

if resume == "1":
    if not inventory["complete_steps"]:
        if inventory["has_any"]:
            raise SystemExit(
                "RESUME=1 requires a complete checkpoint; recognized checkpoint "
                "artifacts exist but no complete checkpoint is available"
            )
        raise SystemExit(
            "RESUME=1 requires a complete checkpoint; no recognized checkpoint "
            "artifacts were found"
        )
    latest_step = max(inventory["complete_steps"])
    try:
        validate_latest_checkpoint(config, result_dir, latest_step)
    except Exception as exc:
        raise SystemExit(str(exc))
    existing_path = Path(existing_runtime_path)
    if existing_path.is_symlink() or not existing_path.is_file():
        raise SystemExit(
            "RESUME=1 requires an existing regular non-symlink runtime_config.json: "
            f"{existing_path}"
        )
    try:
        with existing_path.open("r", encoding="utf-8") as stream:
            existing_config = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"resume launcher fingerprint is missing or malformed: {exc}")
    if not isinstance(existing_config, dict):
        raise SystemExit("resume launcher fingerprint is missing or malformed")
    existing_fingerprint = existing_config.get("launcher_fingerprint")
    candidate_fingerprint = config.get("launcher_fingerprint")
    if not isinstance(existing_fingerprint, dict) or not isinstance(candidate_fingerprint, dict):
        raise SystemExit("resume launcher fingerprint is missing or malformed")
    if existing_fingerprint != candidate_fingerprint:
        raise SystemExit("resume launcher fingerprint mismatch")
    print("__A5000_CHECKPOINT_MODE__ latest")
else:
    if inventory["has_any"]:
        raise SystemExit(
            "fresh run refuses existing checkpoint artifacts recognized by train.py"
        )
    print("__A5000_CHECKPOINT_MODE__ none")
PY
  )"; then
    die "$inventory_output"
  fi
  status_line="$(printf '%s\n' "$inventory_output" | awk '/^__A5000_CHECKPOINT_MODE__/ { line=$0 } END { print line }')"
  if [[ -z "$status_line" ]]; then
    die "checkpoint inventory did not return a mode: $inventory_output"
  fi
  CHECKPOINT_MODE="${status_line#* }"
}

LOCK_DIR=""
LOCK_OWNER=""
LOCK_HELD=0
CACHE_LOCK_DIR=""
CACHE_LOCK_OWNER=""
CACHE_LOCK_HELD=0
TRANSACTION_ACTIVE=0
CANDIDATE_RUNTIME=""
RUNTIME_BACKUP=""
RUNTIME_BACKUP_SHA256=""
RUNTIME_WAS_PRESENT=0
RUNTIME_PUBLISHED=0

# 职责：为指定结果目录获取独占 launcher 锁。
# 参数/依赖：$1 为结果目录；更新 LOCK_* 全局状态。
# 输出/副作用：创建 <RESULT_DIR>.launcher.lock/owner。
# 安全边界：拒绝 symlink；已存在锁时失败，不覆盖他人锁。
acquire_launcher_lock() {
  local output_dir="$1" parent owner_path
  assert_no_symlink_chain "$output_dir" "RESULT_DIR"
  LOCK_DIR="${output_dir}.launcher.lock"
  assert_no_symlink_chain "$LOCK_DIR" "launcher lock"
  parent="$(dirname -- "$LOCK_DIR")"
  assert_no_symlink_chain "$parent" "launcher lock parent"
  mkdir -p -- "$parent"
  if ! mkdir -- "$LOCK_DIR" 2>/dev/null; then
    die "launcher lock already exists: $LOCK_DIR"
  fi
  LOCK_HELD=1
  LOCK_OWNER="pid=$$ token=$RANDOM"
  owner_path="$LOCK_DIR/owner"
  if ! printf '%s\n' "$LOCK_OWNER" > "$owner_path"; then
    release_launcher_lock
    die "could not write launcher lock owner: $LOCK_DIR"
  fi
}

# 职责：释放当前进程实际持有的结果目录锁。
# 参数/依赖：依赖 LOCK_* 全局状态。
# 输出/副作用：仅在 owner 内容匹配时删除锁。
release_launcher_lock() {
  local owner_path owner_value
  [[ "$LOCK_HELD" == "1" ]] || return 0
  owner_path="$LOCK_DIR/owner"
  if [[ -f "$owner_path" && ! -L "$owner_path" ]]; then
    owner_value="$(<"$owner_path")"
    if [[ "$owner_value" == "$LOCK_OWNER" ]]; then
      rm -f -- "$owner_path"
      rmdir -- "$LOCK_DIR" 2>/dev/null || true
    fi
  fi
  LOCK_HELD=0
  LOCK_DIR=""
  LOCK_OWNER=""
}

# 职责：获取 CACHE_DIR 的生命周期独占锁。
# 参数/依赖：依赖 CACHE_DIR；更新 CACHE_LOCK_* 全局状态。
# 输出/副作用：创建 <CACHE_DIR>.launcher.lock/owner。
# 安全边界：已持有时幂等；不覆盖现有锁。
acquire_cache_lock() {
  local parent owner_path
  [[ "$CACHE_LOCK_HELD" == "0" ]] || return 0
  assert_no_symlink_chain "$CACHE_DIR" "CACHE_DIR"
  CACHE_LOCK_DIR="${CACHE_DIR}.launcher.lock"
  assert_no_symlink_chain "$CACHE_LOCK_DIR" "cache launcher lock"
  parent="$(dirname -- "$CACHE_LOCK_DIR")"
  assert_no_symlink_chain "$parent" "cache launcher lock parent"
  mkdir -p -- "$parent"
  if ! mkdir -- "$CACHE_LOCK_DIR" 2>/dev/null; then
    die "cache launcher lock already exists: $CACHE_LOCK_DIR"
  fi
  CACHE_LOCK_HELD=1
  CACHE_LOCK_OWNER="pid=$$ token=$RANDOM"
  owner_path="$CACHE_LOCK_DIR/owner"
  if ! printf '%s\n' "$CACHE_LOCK_OWNER" > "$owner_path"; then
    release_cache_lock
    die "could not write cache launcher lock owner: $CACHE_LOCK_DIR"
  fi
}

# 职责：释放当前进程实际持有的缓存锁。
# 参数/依赖：依赖 CACHE_LOCK_* 全局状态。
# 输出/副作用：仅在 owner 内容匹配时删除锁。
release_cache_lock() {
  local owner_path owner_value
  [[ "$CACHE_LOCK_HELD" == "1" ]] || return 0
  owner_path="$CACHE_LOCK_DIR/owner"
  if [[ -f "$owner_path" && ! -L "$owner_path" ]]; then
    owner_value="$(<"$owner_path")"
    if [[ "$owner_value" == "$CACHE_LOCK_OWNER" ]]; then
      rm -f -- "$owner_path"
      rmdir -- "$CACHE_LOCK_DIR" 2>/dev/null || true
    fi
  fi
  CACHE_LOCK_HELD=0
  CACHE_LOCK_DIR=""
  CACHE_LOCK_OWNER=""
}

# 职责：保证 RESUME=0 不覆盖既有训练产物。
# 参数/依赖：依赖 RESULT_DIR、RUNTIME_CONFIG 和 RESUME。
# 安全边界：只允许目录不存在、空目录，或仅含现有普通 runtime 配置。
validate_fresh_result_dir() {
  local entry had_dotglob=0 had_nullglob=0
  local -a entries=()
  [[ "$RESUME" == "0" ]] || return 0
  [[ -e "$RESULT_DIR" ]] || return 0
  if [[ -L "$RESULT_DIR" || ! -d "$RESULT_DIR" ]]; then
    die "fresh run requires an empty RESULT_DIR; choose a new RESULT_DIR or archive/remove the prior partial run"
  fi
  shopt -q dotglob && had_dotglob=1
  shopt -q nullglob && had_nullglob=1
  shopt -s dotglob nullglob
  entries=("$RESULT_DIR"/*)
  [[ "$had_dotglob" == "1" ]] || shopt -u dotglob
  [[ "$had_nullglob" == "1" ]] || shopt -u nullglob
  for entry in "${entries[@]}"; do
    if [[ "$entry" == "$RUNTIME_CONFIG" && -f "$entry" && ! -L "$entry" ]]; then
      continue
    fi
    die "fresh run refuses existing result artifacts; choose a new RESULT_DIR or archive/remove the prior partial run"
  done
}

# 职责：备份旧 runtime 后原子发布已验证候选配置。
# 参数/依赖：依赖 CANDIDATE_RUNTIME、RUNTIME_CONFIG 和事务全局状态。
# 输出/副作用：可能创建备份并替换 runtime_config.json。
# 安全边界：拒绝 symlink/非普通目标，保留可回滚备份。
publish_runtime_candidate() {
  local destination="$RUNTIME_CONFIG" parent
  assert_no_symlink_chain "$destination" "RUNTIME_CONFIG"
  [[ -n "$CANDIDATE_RUNTIME" && -f "$CANDIDATE_RUNTIME" ]] \
    || die "runtime candidate is missing: $CANDIDATE_RUNTIME"
  if [[ -L "$destination" || ( -e "$destination" && ! -f "$destination" ) ]]; then
    die "runtime publication destination must be an existing regular file or absent: $destination"
  fi
  parent="$(dirname -- "$destination")"
  assert_no_symlink_chain "$parent" "runtime publication parent"
  if ! mkdir -p -- "$parent"; then
    die "could not create runtime publication parent: $parent"
  fi
  RUNTIME_BACKUP="$parent/.runtime_config.backup.$$.$RANDOM"
  if [[ -f "$destination" ]]; then
    if ! cp -- "$destination" "$RUNTIME_BACKUP"; then
      die "could not back up runtime config: $destination"
    fi
    if ! RUNTIME_BACKUP_SHA256="$(sha256sum -- "$RUNTIME_BACKUP" | awk '{print $1}')"; then
      die "could not fingerprint runtime backup: $RUNTIME_BACKUP"
    fi
    RUNTIME_WAS_PRESENT=1
  fi
  if [[ "${A5000_WRAPPER_TEST_FAIL_PUBLICATION:-0}" == "1" ]]; then
    die "test publication failure"
  fi
  if ! mv -- "$CANDIDATE_RUNTIME" "$destination"; then
    die "could not publish runtime config: $destination"
  fi
  RUNTIME_PUBLISHED=1
  CANDIDATE_RUNTIME=""
}

# 职责：训练失败时恢复发布前 runtime 状态。
# 参数/依赖：依赖 RUNTIME_* 事务状态。
# 输出/副作用：恢复旧文件或删除新文件；失败时保留备份并报告路径。
rollback_runtime() {
  local failure=0 restore_temp="" restored_sha=""
  if [[ "$RUNTIME_PUBLISHED" == "1" ]]; then
    if [[ "$RUNTIME_WAS_PRESENT" == "1" ]]; then
      if [[ ! -f "$RUNTIME_BACKUP" || -L "$RUNTIME_BACKUP" ]]; then
        failure=1
      elif [[ "${A5000_WRAPPER_TEST_FAIL_ROLLBACK_RESTORE:-0}" == "1" ]]; then
        failure=1
      else
        restore_temp="$(dirname -- "$RUNTIME_CONFIG")/.runtime_config.restore.$$.$RANDOM"
        if ! cp -- "$RUNTIME_BACKUP" "$restore_temp" || ! mv -f -- "$restore_temp" "$RUNTIME_CONFIG"; then
          failure=1
        elif [[ ! -f "$RUNTIME_CONFIG" || -L "$RUNTIME_CONFIG" ]]; then
          failure=1
        elif ! restored_sha="$(sha256sum -- "$RUNTIME_CONFIG" | awk '{print $1}')"; then
          failure=1
        elif [[ "$restored_sha" != "$RUNTIME_BACKUP_SHA256" ]]; then
          failure=1
        fi
      fi
    elif [[ ! -L "$RUNTIME_CONFIG" ]]; then
      if ! rm -f -- "$RUNTIME_CONFIG" || [[ -e "$RUNTIME_CONFIG" || -L "$RUNTIME_CONFIG" ]]; then
        failure=1
      fi
    else
      failure=1
    fi
  fi
  if [[ "$failure" != "0" ]]; then
    if [[ -n "$RUNTIME_BACKUP" ]]; then
      printf 'error: runtime rollback failed; manually restore %s to %s\n' \
        "$RUNTIME_BACKUP" "$RUNTIME_CONFIG" >&2
    else
      printf 'error: runtime rollback failed; manually remove %s\n' "$RUNTIME_CONFIG" >&2
    fi
    [[ -z "$restore_temp" ]] || rm -f -- "$restore_temp"
    return 1
  fi
  if [[ -n "$RUNTIME_BACKUP" ]] && ! rm -f -- "$RUNTIME_BACKUP"; then
    printf 'error: runtime rollback cleanup failed; manually restore %s to %s\n' \
      "$RUNTIME_BACKUP" "$RUNTIME_CONFIG" >&2
    return 1
  fi
  RUNTIME_PUBLISHED=0
  RUNTIME_WAS_PRESENT=0
  RUNTIME_BACKUP=""
  RUNTIME_BACKUP_SHA256=""
  return 0
}

DRY_RUNTIME_ROOT=""
# 职责：按 EXIT 顺序回滚 runtime 事务、释放 launcher/cache 锁并清理临时目录。
# 参数/依赖：依赖事务、锁和 DRY_RUNTIME_ROOT 全局状态。
# 输出/副作用：最终保持原退出码，或 runtime 回滚/备份清理失败时为 1。
# 安全边界：顺序为 runtime 事务、launcher 锁、cache 锁、临时目录；不删除他人锁。
cleanup() {
  local status="$?" rollback_status=0
  trap - EXIT
  set +e
  if [[ "$TRANSACTION_ACTIVE" == "1" ]]; then
    if [[ "$status" != "0" ]]; then
      if ! rollback_runtime; then
        rollback_status=1
      fi
    else
      if [[ -n "$RUNTIME_BACKUP" ]]; then
        if rm -f -- "$RUNTIME_BACKUP"; then
          RUNTIME_BACKUP=""
          RUNTIME_BACKUP_SHA256=""
        else
          rollback_status=1
          printf 'error: runtime backup cleanup failed; manually remove %s\n' \
            "$RUNTIME_BACKUP" >&2
        fi
      fi
    fi
    [[ -z "$CANDIDATE_RUNTIME" ]] || rm -f -- "$CANDIDATE_RUNTIME"
    release_launcher_lock
    TRANSACTION_ACTIVE=0
  fi
  release_cache_lock
  if [[ -n "$DRY_RUNTIME_ROOT" ]]; then
    rm -rf -- "$DRY_RUNTIME_ROOT"
  fi
  if [[ "$rollback_status" != "0" ]]; then
    status=1
  fi
  exit "$status"
}
trap cleanup EXIT

# 职责：预检缓存、生成 runtime、验证 checkpoint 并启动单卡训练。
# 参数/依赖：依赖全部训练、缓存、结果路径和模式全局变量。
# 输出/副作用：非 dry-run 时持锁并写结果；dry-run 只使用临时 runtime。
# 安全边界：fresh 禁止覆盖产物；resume 要求完整 checkpoint 和匹配指纹。
run_train() {
  local runtime_path="$RUNTIME_CONFIG" checkpoint runtime_parent
  if [[ "$DRY_RUN" == "1" ]]; then
    DRY_RUNTIME_ROOT="$(mktemp -d)"
    runtime_path="$DRY_RUNTIME_ROOT/runtime_config.json"
    if [[ -f "$CONFIG_TEMPLATE" && -f "$CACHE_DIR/$PART_NAME.metadata.json" ]]; then
      printf '[dry-run] manifest-only cache validation\n'
      preflight_metadata_cache
      write_runtime_config "$runtime_path"
      if [[ "$RESUME" == "1" ]]; then
        checkpoint_mode "$runtime_path"
        checkpoint="$CHECKPOINT_MODE"
      fi
      printf '[dry-run] generated runtime config summary: %s\n' "$runtime_path"
    else
      if [[ "$RESUME" == "1" ]]; then
        die "dry-run resume requires verified cache metadata at $CACHE_DIR/$PART_NAME.metadata.json"
      fi
      printf '[dry-run] runtime config not generated; verified metadata is unavailable at %s\n' \
        "$CACHE_DIR/$PART_NAME.metadata.json"
    fi
  else
    acquire_cache_lock
    preflight_cache
    acquire_launcher_lock "$RESULT_DIR"
    TRANSACTION_ACTIVE=1
    validate_fresh_result_dir
    mkdir -p -- "$RESULT_DIR"
    runtime_parent="$(dirname -- "$RUNTIME_CONFIG")"
    CANDIDATE_RUNTIME="$runtime_parent/.runtime_config.candidate.$$.$RANDOM.json"
    write_runtime_config "$CANDIDATE_RUNTIME"
    checkpoint_mode "$CANDIDATE_RUNTIME"
    publish_runtime_candidate
    runtime_path="$RUNTIME_CONFIG"
    checkpoint="$CHECKPOINT_MODE"
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    if [[ "$RESUME" != "1" ]]; then
      checkpoint=none
    fi
  fi
  local pythonpath="$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  local -a train_command=(
    env
    "PYTHONHASHSEED=42"
    "PYTHONPATH=$pythonpath"
    "CUDA_VISIBLE_DEVICES=$GPU_ID"
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    "$PYTHON"
    "$TRAIN_SCRIPT"
    --config "$runtime_path"
    --output_dir "$RESULT_DIR"
    --load_dir "$RESULT_DIR"
    --ckpt "$checkpoint"
    --data_dir "$CACHE_DIR"
    --max_steps "$MAX_STEPS"
    --num_gpus 1
    --auto_retry 0
  )
  run_command "${train_command[@]}"
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[dry-run] no persistent result or runtime artifacts created\n'
  fi
}

case "$MODE" in
  train)
    run_train
    ;;
  cache)
    run_cache
    ;;
  all)
    run_cache
    run_train
    ;;
esac
