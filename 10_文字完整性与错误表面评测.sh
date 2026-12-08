#!/usr/bin/env bash
# 功能：读取最终GLB的冻结来源缓冲与独立评测标注，计算文字/表面指标；不修改纹理、不训练。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ "${1:-}" == "--help" ]]; then
    printf '用法: bash %s [--allow-provisional] [--no-ocr] [--complete-threshold 0.98]\n' "$0"
    printf '默认要求人工核验标注；未核验候选只能用 --allow-provisional，不能当作论文真值。\n'
    printf '环境变量: GENRECON_RESEARCH_PYTHON / GENRECON_SCENE_DIR / GENRECON_EVAL_PART\n'
    printf '环境变量: GENRECON_EVAL_RENDER / GENRECON_EVAL_ANNOTATIONS / GENRECON_EVAL_OUTPUT\n'
    exit 0
fi
PYTHON="${GENRECON_RESEARCH_PYTHON:-python3}"
SCENE="${GENRECON_SCENE_DIR:-output/2F-DT-part01_zup}"
PART="${GENRECON_EVAL_PART:-chunk_006}"
RENDER="${GENRECON_EVAL_RENDER:-$SCENE/measured_evaluation/$PART/baseline}"
ANNOTATIONS="${GENRECON_EVAL_ANNOTATIONS:-$SCENE/measured_evaluation/review_v1/annotations.proposed.json}"
OUTPUT="${GENRECON_EVAL_OUTPUT:-$SCENE/measured_evaluation/$PART/evaluated_$(date +%Y%m%d_%H%M%S)}"
# 兼容本工作区已安装的CPU评测依赖；可用环境变量指定自己的Python，无需GPU。
if [[ -d /tmp/genrecon-modern-deps ]]; then
    export PYTHONPATH="/tmp/genrecon-modern-deps${PYTHONPATH:+:$PYTHONPATH}"
fi
# --complete-threshold：固定文字区域被观测纹理覆盖的比例门槛，默认98%。
# 完整可读恢复还要求整条标注文本识别一致；CER独立报告，不能只看此严格指标。
# --no-ocr：只计算几何覆盖/分区指标，CER和完整可读恢复为N/A，而不是0。
# 缺失表面标签保留在上下界中；没有接受任何像素时，错误率为N/A。
"$PYTHON" -m nb_code.evaluate_texture_observations --scene-dir "$SCENE" --render "$RENDER" \
    --annotations "$ANNOTATIONS" --part "$PART" --output "$OUTPUT" "$@"
