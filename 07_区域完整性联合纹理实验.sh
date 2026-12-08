#!/usr/bin/env bash
# 07 - S0–S2 独立开发实验：检测、协议审计、原子区域与先验/相机联合决策。
# 不训练网络，不覆盖已有最佳结果；CPU 可执行 detect/audit，run 需要 CUDA。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="${GENRECON_RESEARCH_PYTHON:-python3}"
if [[ -d /tmp/genrecon-modern-deps ]]; then
    export PYTHONPATH="/tmp/genrecon-modern-deps${PYTHONPATH:+:$PYTHONPATH}"
fi
SCENE="${GENRECON_SCENE_DIR:-output/2F-DT-part01_zup}"
PART="${GENRECON_PART:-chunk_007}"
DETECTIONS="${GENRECON_DETECTIONS:-$SCENE/joint_v2_input_detections.json}"
OUTPUT="${GENRECON_JOINT_OUTPUT:-$SCENE/joint_v2_s0_s2/$PART}"
MODE="${1:-run}"
shift "$(( $# > 0 ? 1 : 0 ))"
case "$MODE" in
    --help|-h)
        printf '用法: bash %s {detect|audit|run} [额外参数]\n' "$0"
        printf '默认 run：原始 mesh/UV 不变，已有完整结果校验后复用。\n'
        printf '关键参数: --atlas-size 1024 --visibility-size 1024 --cell-size 0.15 --smoothness 0.001\n'
        printf '新配置请指定新 GENRECON_JOINT_OUTPUT，避免混用候选缓存。\n'
        printf '说明: docs/texture_joint_v2_usage.md\n'
        ;;
    detect)
        # 只使用输入照片，缓存不保存 OCR 识别出的文字字符串。
        "$PYTHON" -m nb_code.detect_texture_details_v2 --scene-dir "$SCENE" --output "$DETECTIONS" "$@"
        ;;
    audit)
        "$PYTHON" -m nb_code.audit_texture_protocol_v2 --protocol "$OUTPUT/protocol.json" \
            --output "$OUTPUT/protocol_audit.json" "$@"
        ;;
    run)
        if [[ ! -f "$DETECTIONS" ]]; then
            printf '缺少检测缓存，请先运行: bash %s detect\n' "$0" >&2
            exit 2
        fi
        # 默认所有相机；可用 --cameras 指定开发对照，不把 007 当作新终测。
        "$PYTHON" -m nb_code.run_joint_texture_v2 --scene-dir "$SCENE" --part "$PART" \
            --detections "$DETECTIONS" --output "$OUTPUT" "$@"
        ;;
    *) printf '未知模式: %s，使用 --help 查看说明。\n' "$MODE" >&2; exit 2 ;;
esac
