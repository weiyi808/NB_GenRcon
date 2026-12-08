#!/usr/bin/env bash
# 08 - 精确可见性、同视角证据、面域主来源与4096重验证；旧最佳结果不覆盖。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ "${1:-}" == "--help" ]]; then
    printf '用法: bash %s [--parts chunk_007 chunk_006 ...] [参数]\n' "$0"
    printf '需要 CUDA/nvdiffrast、PyMaxflow、embreex；输入检测先用07脚本生成。\n'
    printf '默认复用已验证结果；不同方法配置请改 GENRECON_OPT_OUTPUT。\n'
    printf '参数: --stage collect|refine|native|run --native-size 4096 --device cuda:0\n'
    printf '细节对照: --policy all --surface-seed detail；请使用新的输出目录。\n'
    printf '006分区对照: --proposal-policy typed --cell-size 0.15；文字核心不可拆，普通边缘可细分。\n'
    exit 0
fi
PYTHON="${GENRECON_RESEARCH_PYTHON:-python3}"
if [[ -d /tmp/genrecon-modern-deps ]]; then
    export PYTHONPATH="/tmp/genrecon-modern-deps${PYTHONPATH:+:$PYTHONPATH}"
fi
SCENE="${GENRECON_SCENE_DIR:-output/2F-DT-part01_zup}"
DETECTIONS="${GENRECON_DETECTIONS:-$SCENE/joint_v2_input_detections.json}"
OUTPUT="${GENRECON_OPT_OUTPUT:-$SCENE/continuous_texture/method_v1}"
"$PYTHON" -m nb_code.optimize_texture_batch --scene-dir "$SCENE" --detections "$DETECTIONS" \
    --output-root "$OUTPUT" "$@"
