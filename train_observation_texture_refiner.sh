#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMON_DIR="$(git -C "$SCRIPT_DIR" rev-parse --git-common-dir)"
if [[ "$COMMON_DIR" != /* ]]; then
    COMMON_DIR="$(cd "$SCRIPT_DIR/$COMMON_DIR" && pwd)"
fi
MAIN_ROOT="$(dirname "$COMMON_DIR")"

SCENE_DIR="$MAIN_ROOT/output/2F-DT-part01_zup"
IMAGE_ROOT="$MAIN_ROOT/testdata/2F-DT-part01_zup"
PART_NAME="chunk_007"
CACHE_DIR=""
RESULTS_DIR="$SCRIPT_DIR/results/observation_texture_refiner_chunk007"
GPU_ID="${GPU_ID:-0}"
CACHE_ONLY=0
TRAIN_ONLY=0
PROFILE=0
MAX_STEPS=""

if [[ -x /media/b/E28291088290E279/condadata/envs/genrecon/bin/python ]]; then
    PYTHON_BIN="${PYTHON_BIN:-/media/b/E28291088290E279/condadata/envs/genrecon/bin/python}"
else
    PYTHON_BIN="${PYTHON_BIN:-python}"
fi

usage() {
    cat <<'EOF'
用法：./train_observation_texture_refiner.sh [选项]

选项：
  --scene-dir PATH    GenRecon 输出目录
  --image-root PATH   原始图像数据根目录
  --part-name NAME    训练 chunk，默认 chunk_007
  --cache-dir PATH    训练缓存目录
  --results-dir PATH  训练结果目录
  --gpu-id ID         使用的单张 GPU，默认 0
  --cache-only        只生成缓存
  --train-only        只训练，要求缓存已存在
  --profile           运行 200-step profiler
  --max-steps N       覆盖训练步数（正整数）
  -h, --help          显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scene-dir) SCENE_DIR="$2"; shift 2 ;;
        --image-root) IMAGE_ROOT="$2"; shift 2 ;;
        --part-name) PART_NAME="$2"; shift 2 ;;
        --cache-dir) CACHE_DIR="$2"; shift 2 ;;
        --results-dir) RESULTS_DIR="$2"; shift 2 ;;
        --gpu-id) GPU_ID="$2"; shift 2 ;;
        --cache-only) CACHE_ONLY=1; shift ;;
        --train-only) TRAIN_ONLY=1; shift ;;
        --profile) PROFILE=1; shift ;;
        --max-steps) MAX_STEPS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "未知选项：$1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ "$CACHE_ONLY" -eq 1 && "$TRAIN_ONLY" -eq 1 ]]; then
    echo "--cache-only 与 --train-only 不能同时使用" >&2
    exit 2
fi
if [[ -n "$MAX_STEPS" && ! "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]]; then
    echo "--max-steps 必须是正整数" >&2
    exit 2
fi

if [[ -z "$CACHE_DIR" ]]; then
    CACHE_DIR="$SCENE_DIR/observation_texture_cache"
fi

if [[ "$TRAIN_ONLY" -eq 0 ]]; then
    echo "[1/2] 构建观测纹理训练缓存：$CACHE_DIR/$PART_NAME.pt"
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" \
        "$SCRIPT_DIR/nb_code/prepare_observation_texture_training_cache.py" \
        --scene-dir "$SCENE_DIR" \
        --image-root "$IMAGE_ROOT" \
        --output-dir "$CACHE_DIR" \
        --part-name "$PART_NAME" \
        --device cuda:0 \
        --visibility-size 512 \
        --max-condition-views 8 \
        --target-stride 5 \
        --depth-tolerance 0.02 \
        --max-points 250000
fi

if [[ "$CACHE_ONLY" -eq 1 ]]; then
    exit 0
fi

if [[ ! -f "$CACHE_DIR/$PART_NAME.pt" ]]; then
    echo "训练缓存不存在：$CACHE_DIR/$PART_NAME.pt" >&2
    exit 1
fi

echo "[2/2] 训练冻结解码输出的观测融合模型：$RESULTS_DIR"
TRAIN_ARGS=(
    "$SCRIPT_DIR/train.py"
    --config "$SCRIPT_DIR/configs/texture_refinement/observation_refiner_frozen_decoder_512.json"
    --output_dir "$RESULTS_DIR"
    --data_dir "$CACHE_DIR/$PART_NAME.pt"
    --num_gpus 1
    --auto_retry 0
)
if [[ "$PROFILE" -eq 1 ]]; then
    TRAIN_ARGS+=(--profile)
    if [[ -z "$MAX_STEPS" ]]; then
        MAX_STEPS=200
    fi
fi
if [[ -n "$MAX_STEPS" ]]; then
    TRAIN_ARGS+=(--max_steps "$MAX_STEPS")
fi
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" "${TRAIN_ARGS[@]}"
