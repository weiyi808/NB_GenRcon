#!/usr/bin/env bash
# GenRecon 场景推理脚本
#
# Usage:
#   conda activate genrecon
#   ./infer_genrecon.sh              # 仅 reconstruct_scene
#   ./infer_genrecon.sh --glb        # 推理完成后转 scene.glb
#
# 注意事项（详见下方参数区注释）：
#   1. 脚本会自动切换到 CONDA_ENV（默认 genrecon）；也可手动 conda activate genrecon
#   2. Iphone 模式依赖 open3d（已在 genrecon 环境安装，勿用系统/base python）
#   3. HuggingFace 需通过 DINOv3 门禁：https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
#      登录：hf auth login  或  export HF_TOKEN="hf_xxx"
#   3. checkpoint 必须与 config.json 成对（见 SS_CKPT 等路径说明）
#   4. Iphone 模式要求 SCENE_PATH 下有 colmap/{cameras,images,points3D}.txt

# ========================= 在此填写参数 =========================

# conda 环境名（脚本未在该环境中时会自动 conda run 切换）
CONDA_ENV="genrecon"

# 场景名（只需改这一处；输入/输出路径自动拼接）
SCENE_NAME="2F-DT-part01_zup"
SCENE_PATH="/media/b/workspace/projects/vision/GenRecon/testdata/${SCENE_NAME}"
OUTPUT_PATH="/media/b/workspace/projects/vision/GenRecon/output/${SCENE_NAME}"

# 推理模式：
#   Iphone          - 自建 COLMAP 数据（手机/自定义扫描）
#   Scannet_colmap  - ScanNet++ DSLR COLMAP
#   Scannet_iphone  - ScanNet++ iPhone
#   Scannet_gt      - ScanNet++ GT
#   Sage_gt         - SAGE-10k GT
MODE="Iphone"

# checkpoint 路径（须满足：.../某目录/ckpts/xxx.pt 且 .../某目录/config.json 存在）
SS_CKPT="ckpts/ss/ckpts/sparse_structure.pt"
SHAPE_CKPT="ckpts/shape/ckpts/shape_slat.pt"
TEX_CKPT="ckpts/tex/ckpts/texture_slat.pt"

# 分辨率 pipeline（官方 finetune 权重用 512）
PIPELINE="512"

# pipeline 采样配置（默认 original.json；iPhone 全帧可试 texture.json）
PIPELINE_CONFIG="configs/pipelines/texture.json"

# 随机种子
SEED=42

# 每个场景使用的输入视角数（显存紧张时调小，如 16；iPhone 全帧可设 999）
NUM_IMGS_PER_SCENE=999

# 显存优化：投影分批体素数，越小峰值显存越低（8192 → 2048 → 1024）
PROJ_BATCH_VOXELS=8192

# Iphone 模式 chunk 参数（显存紧张时可增大 chunk_size_factor 减少 chunk 数）
CHUNK_SIZE_FACTOR=1.08
MIN_OVERLAP_FACTOR=4
COLMAP_SUBDIR="colmap"

# 稀疏点云过滤（数百～数千点的 COLMAP 会自动跳过 radius 过滤；极稀疏时可设 SKIP_POINT_CLEANING=true）
STAT_STD_RATIO=3.0
RADIUS_NB_POINTS=7
RADIUS_M=0.2
SKIP_POINT_CLEANING=true

# occupancy 阈值：越高越稀疏（默认 -1.0 较宽松）
OCC_THRESHOLD=-1.0

# 是否保存中间可视化图（scene/ 与 chunk_*/cond2d.png）
SAVE_IMGS=true

# GLB 转换（推理成功后执行 chunked_to_glb.py）
RUN_GLB=false
GLB_TEXTURE_SIZE=4096

# ================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 未在目标 conda 环境时自动切换（避免 base python 缺 open3d 等包）
if [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" && "${GENRECON_INFER_REEXEC:-}" != "1" ]]; then
    if command -v conda &>/dev/null && conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
        export GENRECON_INFER_REEXEC=1
        exec conda run --no-capture-output -n "$CONDA_ENV" bash "$0" "$@"
    fi
    echo "Error: 请先执行 conda activate $CONDA_ENV"
    echo "       （当前环境缺少 open3d 等依赖，不要用 base/system 的 python）"
    exit 1
fi

for arg in "$@"; do
    case "$arg" in
        --glb) RUN_GLB=true ;;
    esac
done

if [[ ! -d "$SCENE_PATH" ]]; then
    echo "Error: SCENE_PATH 不存在: $SCENE_PATH"
    exit 1
fi

if [[ "$MODE" == "Iphone" && ! -f "$SCENE_PATH/$COLMAP_SUBDIR/cameras.txt" ]]; then
    echo "Error: Iphone 模式需要 $SCENE_PATH/$COLMAP_SUBDIR/cameras.txt"
    exit 1
fi

for ckpt in "$SS_CKPT" "$SHAPE_CKPT" "$TEX_CKPT"; do
    if [[ ! -f "$ckpt" ]]; then
        echo "Error: checkpoint 不存在: $ckpt"
        exit 1
    fi
    ckpt_dir="$(dirname "$(realpath "$ckpt")")"
    run_dir="$(dirname "$ckpt_dir")"
    if [[ ! -f "$run_dir/config.json" ]]; then
        echo "Error: 缺少 config.json: $run_dir/config.json"
        echo "       请将对应训练 config 复制为 config.json，与 ckpt 目录成对放置。"
        exit 1
    fi
done

mkdir -p "$OUTPUT_PATH"

EXTRA_ARGS=()
if [[ "$SAVE_IMGS" == true ]]; then
    EXTRA_ARGS+=(--save_imgs)
fi

if [[ "$SKIP_POINT_CLEANING" == true ]]; then
    EXTRA_ARGS+=(--skip_point_cleaning)
fi

if [[ "$MODE" == "Iphone" ]]; then
    EXTRA_ARGS+=(
        --colmap_subdir "$COLMAP_SUBDIR"
        --chunk_size_factor "$CHUNK_SIZE_FACTOR"
        --stat_std_ratio "$STAT_STD_RATIO"
        --radius_nb_points "$RADIUS_NB_POINTS"
        --radius_m "$RADIUS_M"
    )
fi

echo "[infer_genrecon] mode=$MODE  scene=$SCENE_PATH  out=$OUTPUT_PATH"

# python reconstruct_scene.py \
#     --mode "$MODE" \
#     --path "$SCENE_PATH" \
#     --output_path "$OUTPUT_PATH" \
#     --ss_ckpt "$SS_CKPT" \
#     --shape_ckpt "$SHAPE_CKPT" \
#     --tex_ckpt "$TEX_CKPT" \
#     --pipeline "$PIPELINE" \
#     --pipeline_config "$PIPELINE_CONFIG" \
#     --num_imgs_per_scene "$NUM_IMGS_PER_SCENE" \
#     --seed "$SEED" \
#     --proj_batch_voxels "$PROJ_BATCH_VOXELS" \
#     --min_overlap_factor "$MIN_OVERLAP_FACTOR" \
#     --occ_threshold "$OCC_THRESHOLD" \
#     "${EXTRA_ARGS[@]}"

echo "[infer_genrecon] reconstruct_scene 完成 → $OUTPUT_PATH"

if [[ "$RUN_GLB" == true ]]; then
    if [[ ! -f "$OUTPUT_PATH/to_glb_inputs.pt" || ! -f "$OUTPUT_PATH/chunk_inputs.pt" ]]; then
        echo "Error: 缺少 GLB 转换输入，请确认 reconstruct_scene 已成功。"
        exit 1
    fi
    echo "[infer_genrecon] 转换 scene.glb ..."
    python chunked_to_glb.py \
        --inputs "$OUTPUT_PATH/to_glb_inputs.pt" \
        --chunk_inputs "$OUTPUT_PATH/chunk_inputs.pt" \
        --output_dir "$OUTPUT_PATH" \
        --texture_size "$GLB_TEXTURE_SIZE"
    echo "[infer_genrecon] GLB 完成 → $OUTPUT_PATH/scene.glb"
fi
