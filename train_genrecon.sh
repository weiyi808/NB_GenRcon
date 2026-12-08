#!/usr/bin/env bash
# GenRecon training launcher
#
# Usage:
#   ./train_genrecon.sh        # 使用下方 DEFAULT_STEP
#   ./train_genrecon.sh 1      # Sparse Structure
#   ./train_genrecon.sh 2      # Shape SLat
#   ./train_genrecon.sh 3      # Texture SLat

# ========================= 在此填写参数 =========================

# 数据集根目录（需包含 SAGE/ 与 SAGE_val/）
DATA_ROOT="/media/b/workspace/projects/vision/GenRecon/testdata/2F-DT-part01_zup"

# 默认训练步骤：1=Sparse Structure, 2=Shape SLat, 3=Texture SLat
DEFAULT_STEP=1

# 各阶段输出目录
OUTPUT_DIR_SS="results/ss_gen"
OUTPUT_DIR_SHAPE="results/shape_gen"
OUTPUT_DIR_TEX="results/tex_gen"

# latent 子路径（相对 DATA_ROOT/<SAGE|SAGE_val>/）
SS_LATENT="ss_latents/ss_enc_conv3d_16l8_fp16_64"
SHAPE_LATENT="shape_latents/shape_enc_next_dc_f16c32_fp16_512"
TEX_LATENT="pbr_latents/tex_enc_next_dc_f16c32_fp16_512"

# ================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

STEP="${1:-$DEFAULT_STEP}"

if [[ "$DATA_ROOT" == "/path/to/data" || -z "$DATA_ROOT" ]]; then
    echo "Error: 请先在脚本顶部设置 DATA_ROOT。"
    exit 1
fi

case "$STEP" in
    1)
        echo "[train_genrecon] Step 1/3: Sparse Structure"
        python train.py \
            --config configs/gen/ss_flow_img/genrecon.json \
            --output_dir "$OUTPUT_DIR_SS" \
            --data_dir "{\"SAGE\": {\"base\": \"${DATA_ROOT}/SAGE\", \"ss_latent\": \"${DATA_ROOT}/SAGE/${SS_LATENT}\"}}" \
            --val_data_dir "{\"SAGE\": {\"base\": \"${DATA_ROOT}/SAGE_val\", \"ss_latent\": \"${DATA_ROOT}/SAGE_val/${SS_LATENT}\"}}"
        ;;
    2)
        echo "[train_genrecon] Step 2/3: Shape SLat"
        python train.py \
            --config configs/gen/slat_flow_img2shape/genrecon_512.json \
            --output_dir "$OUTPUT_DIR_SHAPE" \
            --data_dir "{\"SAGE\": {\"base\": \"${DATA_ROOT}/SAGE\", \"shape_latent\": \"${DATA_ROOT}/SAGE/${SHAPE_LATENT}\"}}" \
            --val_data_dir "{\"SAGE\": {\"base\": \"${DATA_ROOT}/SAGE_val\", \"shape_latent\": \"${DATA_ROOT}/SAGE_val/${SHAPE_LATENT}\"}}"
        ;;
    3)
        echo "[train_genrecon] Step 3/3: Texture SLat"
        python train.py \
            --config configs/gen/slat_flow_imgshape2tex/genrecon_512.json \
            --output_dir "$OUTPUT_DIR_TEX" \
            --data_dir "{\"SAGE\": {\"base\": \"${DATA_ROOT}/SAGE\", \"shape_latent\": \"${DATA_ROOT}/SAGE/${SHAPE_LATENT}\", \"pbr_latent\": \"${DATA_ROOT}/SAGE/${TEX_LATENT}\"}}" \
            --val_data_dir "{\"SAGE\": {\"base\": \"${DATA_ROOT}/SAGE_val\", \"shape_latent\": \"${DATA_ROOT}/SAGE_val/${SHAPE_LATENT}\", \"pbr_latent\": \"${DATA_ROOT}/SAGE_val/${TEX_LATENT}\"}}"
        ;;
    *)
        echo "Error: 无效步骤 '${STEP}'，请选择 1、2 或 3。"
        exit 1
        ;;
esac
