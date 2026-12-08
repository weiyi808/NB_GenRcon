#!/usr/bin/env bash
# 功能：独立启动 Blender，导入完整大厅并自动显示贴图；终端等待到窗口关闭。
# 默认纯色诊断模式；--texture 恢复贴图。不修改模型，不保存大型 blend 文件。
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODE=single
MODEL=""
SELECTOR=""
show_help() {
    printf '%s\n' \
        '用法：bash 18_Blender一键打开大厅纹理.sh [--original|--new] [--solid|--texture]' \
        '也支持：bash 18_Blender一键打开大厅纹理.sh [--solid|--texture] 模型.glb' \
        '--original：原始 output/2F-DT-part01_zup/scene.glb（不是 colmap 版本）。' \
        '--new：新模型 hall_all_observed_20261208/model/scene_photo_native.glb（默认）。' \
        '默认纯色诊断（不显示贴图）；--texture 使用原来的贴图预览。' \
        '两种模式都关闭物体轮廓描边，避免材质分区被显示为黑缝。' \
        '默认打开 hall_all_observed_20261208/model/scene_photo_native.glb。' \
        '默认 Blender：/home/b/Software/blender-5.0.1-linux-x64/blender' \
        'BLENDER_BIN=/完整路径/blender：指定 Blender 可执行文件。' \
        'PREVIEW_TEXTURE_LIMIT=1024：仅限制显示贴图尺寸，可选 512/1024/2048/4096；不改原图。' \
        'PREVIEW_LOG_DIR=/目录：指定日志目录，默认放在模型旁边的 blender_preview_logs。' \
        '导入 1713 万三角面期间窗口可能无响应，请等待终端出现 READY。' \
        '完成后保持窗口打开；不要反复切换材质预览/渲染模式。'
}
while (( $# )); do
    case "$1" in
        --help|-h) show_help; exit 0 ;;
        --texture) MODE=texture ;;
        --solid) MODE=single ;;
        --original|--new)
            if [[ -n "$MODEL" || -n "$SELECTOR" ]]; then
                printf '只能选择一个模型。\n' >&2; exit 2
            fi
            SELECTOR="$1"
            ;;
        --*) printf '未知参数：%s\n' "$1" >&2; exit 2 ;;
        *)
            if [[ -n "$MODEL" || -n "$SELECTOR" ]]; then
                printf '只能选择一个模型。\n' >&2; exit 2
            fi
            MODEL="$1"
            ;;
    esac
    shift
done
if [[ "$SELECTOR" == "--original" ]]; then
    MODEL="$ROOT/output/2F-DT-part01_zup/scene.glb"
elif [[ -z "$MODEL" ]]; then
    MODEL="$ROOT/output/2F-DT-part01_zup/hall_all_observed_20261208/model/scene_photo_native.glb"
fi
BLENDER="${BLENDER_BIN:-/home/b/Software/blender-5.0.1-linux-x64/blender}"
LIMIT="${PREVIEW_TEXTURE_LIMIT:-1024}"
if [[ ! -f "$MODEL" ]]; then
    printf '模型不存在：%s\n' "$MODEL" >&2
    exit 2
fi
case "$LIMIT" in 512|1024|2048|4096) ;; *) printf '无效的 PREVIEW_TEXTURE_LIMIT\n' >&2; exit 2;; esac
if ! command -v "$BLENDER" >/dev/null 2>&1; then
    printf '找不到 Blender，请设置 BLENDER_BIN=/完整路径/blender\n' >&2
    exit 127
fi
LOG_DIR="${PREVIEW_LOG_DIR:-$(dirname -- "$MODEL")/blender_preview_logs}"
mkdir -p -- "$LOG_DIR" || exit 1
LOG="$LOG_DIR/blender_preview_$(date +%Y%m%d_%H%M%S)_$$.log"
printf '模型：%s\n显示模式：%s\n日志：%s\n独立窗口启动中，请等待 READY；终端保持等待直到 Blender 关闭。\n' "$MODEL" "$MODE" "$LOG"
# 前台运行并透传退出状态；不使用后台任务，也不关闭已有的 Blender 窗口。
"$BLENDER" --factory-startup --python-exit-code 1 \
    --python "$ROOT/nb_code/blender_open_textured_scene.py" -- \
    "$MODEL" --texture-limit "$LIMIT" --mode "$MODE" 2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}
if (( STATUS != 0 )); then
    printf 'Blender 启动/运行失败（%s），请查看：%s\n可通过 BLENDER_BIN 指定你平时能正常打开的 Blender。\n' "$STATUS" "$LOG" >&2
fi
exit "$STATUS"
