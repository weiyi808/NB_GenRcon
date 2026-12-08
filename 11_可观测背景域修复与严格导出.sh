#!/usr/bin/env bash
# 功能：仅补非文字背景；文字与既有照片来源保持不变。CPU选区+CPU严格GLB导出，不训练、不重建几何。
# 本轮是006单表面开发实验，不是完整文字核心方案；正式错误表面率仍需独立标注。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ "${1:-}" == "--help" ]]; then
    printf '用法: bash %s\n' "$0"
    printf '参数通过环境变量或编辑脚本调整；默认不占GPU显存，不自动覆盖旧结果。\n'
    printf 'GENRECON_RESEARCH_PYTHON / GENRECON_SCENE_DIR / GENRECON_DOMAIN_OUTPUT\n'
    printf 'GENRECON_DOMAIN_PARTITION / GENRECON_DOMAIN_REFERENCE / GENRECON_TARGET_SURFACES\n'
    printf 'GENRECON_MAX_PIXEL_ERROR=0.25 / GENRECON_FACE_BATCH=30000\n'
    printf '目标表面ID来自输入物理分区；多个ID用逗号分隔，默认368仅适用于当前006诊断。\n'
    exit 0
fi
if [[ $# -ne 0 ]]; then
    printf '请用 --help 查看环境变量参数。\n' >&2
    exit 2
fi
PYTHON="${GENRECON_RESEARCH_PYTHON:-python3}"
SCENE="${GENRECON_SCENE_DIR:-output/2F-DT-part01_zup}"
# 输入：typed分区提供文字保护；reference提供已经检查过的照片来源，不读取评测标注。
PARTITION="${GENRECON_DOMAIN_PARTITION:-$SCENE/measured_evaluation/chunk006_typed_control/chunk_006/selection}"
REFERENCE="${GENRECON_DOMAIN_REFERENCE:-$SCENE/continuous_texture/method_v1/chunk_006/photo_v3_feedback2}"
OUTPUT="${GENRECON_DOMAIN_OUTPUT:-$SCENE/measured_evaluation/chunk006_observable_bg_v3}"
IFS=',' read -r -a SURFACES <<< "${GENRECON_TARGET_SURFACES:-368}"
# 最大UV误差单位：原照片像素。选区和最终导出共用此值，不可仅放宽选区而忽略导出。
ERROR="${GENRECON_MAX_PIXEL_ERROR:-0.25}"
# 每批三角面数：减小可降低CPU内存峰值；不改变四个内部射线检查或深度相对容差。
BATCH="${GENRECON_FACE_BATCH:-30000}"
"$PYTHON" -m nb_code.select_observable_background --scene-dir "$SCENE" --partition "$PARTITION" \
    --reference-export "$REFERENCE" --surfaces "${SURFACES[@]}" --output "$OUTPUT/selection" \
    --max-pixel-error "$ERROR" --batch-size "$BATCH"
# 任何请求来源在最终检查中被拒绝，就报错，不把静默回退当成成功结果。
"$PYTHON" -m nb_code.export_photo_materials --scene-dir "$SCENE" --selection "$OUTPUT/selection" \
    --output "$OUTPUT/photo" --max-pixel-error "$ERROR" --require-all-sources
printf '结果目录：%s/photo\n' "$OUTPUT"
