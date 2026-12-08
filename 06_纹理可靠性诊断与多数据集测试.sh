#!/usr/bin/env bash
# 06 - 纹理可靠性研究：机制验证与真实数据诊断，不覆盖已有 GLB。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# 可指定独立 Python；本机临时依赖仅在存在时作为后备使用。
PYTHON="${GENRECON_RESEARCH_PYTHON:-python3}"
if [[ -d /tmp/genrecon-modern-deps ]]; then
    export PYTHONPATH="/tmp/genrecon-modern-deps${PYTHONPATH:+:$PYTHONPATH}"
fi
DATA_ROOT="${GENRECON_DATA_ROOT:-/data/genrecon_research/datasets}"
OUTPUT_ROOT="${GENRECON_RESEARCH_OUTPUT:-output/reliability_research}"
MODE="${1:-real}"
shift "$(( $# > 0 ? 1 : 0 ))"

case "$MODE" in
    --help|-h)
        printf '用法: bash %s {download|pilot|real} [额外参数]\n' "$0"
        printf '默认 real：复用缓存和结果，不启动网络训练。参数详见 docs/texture_reliability_research_plan.md\n'
        ;;
    download)
        # 默认只下载公开数据；ScanNet++ 不绕过注册或许可。
        status=0
        "$PYTHON" -m nb_code.prepare_reliability_datasets --root "$DATA_ROOT" --extract "$@" || status=1
        "$PYTHON" -m nb_code.prepare_strings_dataset --root "$DATA_ROOT/strings360" || status=1
        exit "$status"
        ;;
    pilot)
        # 完整默认：256 工作分辨率、5 随机种子、3 类位姿扰动、4 覆盖率。
        # --size 仅控制本机制试验的像素数，不是 GenRecon 解码器分辨率。
        # 可在命令末尾调整 --levels / --seeds / --coverage；不要省略零扰动对照。
        "$PYTHON" -m nb_code.research_texture_reliability \
            --output "$OUTPUT_ROOT/pilot_$(date +%Y%m%d_%H%M%S)" "$@"
        ;;
    real)
        # 复用下载缓存和已有报告。想重算，改 OUTPUT_ROOT，不删除旧结果。
        status=0
        for scene in office delivery_area; do
            model="$DATA_ROOT/eth3d/extracted/$scene/dslr_calibration_undistorted"
            target="$OUTPUT_ROOT/real_eth3d_$scene"
            if [[ -f "$target/records.json" ]]; then
                printf '复用结果: %s\n' "$target"
            elif [[ -f "$model/cameras.txt" ]]; then
                "$PYTHON" -m nb_code.test_real_texture_tracks --scene-root "$(dirname "$model")" \
                    --model "$model" --output "$target" "$@" || status=1
            else
                printf '缺少数据，跳过: %s\n' "$model" >&2
            fi
        done
        for scene in books extinguisher; do
            base="$DATA_ROOT/strings360/$scene"
            target="$OUTPUT_ROOT/real_strings_$scene"
            if [[ -f "$target/records.json" ]]; then
                printf '复用结果: %s\n' "$target"
            elif [[ -f "$base/sparse/0/cameras.bin" ]]; then
                "$PYTHON" -m nb_code.test_real_texture_tracks --scene-root "$base" \
                    --model "$base/sparse/0" --output "$target" "$@" || status=1
            else
                printf '缺少数据，跳过: %s\n' "$base" >&2
            fi
        done
        "$PYTHON" -m nb_code.summarize_reliability --root "$OUTPUT_ROOT"
        exit "$status"
        ;;
    *) printf '用法: bash %s {download|pilot|real} [额外参数]\n' "$0" >&2; exit 2 ;;
esac
