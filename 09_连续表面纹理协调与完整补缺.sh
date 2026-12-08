#!/usr/bin/env bash
# 功能：复用08生成的selection；协调面域主相机，完整补缺，导出照片材质GLB与PNG。
# 不运行GenRecon、不训练网络、不覆盖旧最佳结果，也不合并为全场景GLB。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${GENRECON_RESEARCH_PYTHON:-python3}"
SCENE="${GENRECON_SCENE_DIR:-output/2F-DT-part01_zup}"
ROOT="${GENRECON_OPT_OUTPUT:-$SCENE/continuous_texture/method_v1}"
BASELINE="${GENRECON_BASELINE:-$SCENE/texture_optimization/full_rebuild_20261102_220300}"
# --gpu 0/1：单卡选择；--parts：仅选择已有selection的chunk。
# --integrity-cost 0.02：可行区域退回原纹理的代价，不放宽几何可见性。
# --max-color-error 6：备用照片背景校正后允许的RGB8中位误差。
# --max-pixel-error 0.25：照片UV仿射插值误差上限，单位为原图像素。
# --feedback-rounds 2：严格导出拒绝后最多重新选择两轮；禁止重复选择已拒绝的来源。
# 方法参数变化时用新的 --global-name/--support-name/--photo-name/--preview-name。
"$PYTHON" -m nb_code.finalize_texture_scene --scene-dir "$SCENE" --root "$ROOT" \
    --comparison-root "$BASELINE" "$@"
