#!/usr/bin/env bash
# 固定原始几何和 UV，跨 UV 接缝构造连续区域；默认仅处理 chunk_007。
# PYTHON=/path/to/python bash 04_纹理碎片诊断与优化.sh --audit
# PYTHON=/path/to/python bash 04_纹理碎片诊断与优化.sh
# PYTHON=/path/to/python bash 04_纹理碎片诊断与优化.sh --full
# 参数：COVERAGE=0.3 ANGLE=20 ATLAS_SIZE=4096 VISIBILITY_SIZE=1024 GPU_ID=0。
# --full 仅在单块视觉验收通过后使用；所有产物写入独立目录。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT"
PYTHON_EXECUTABLE="${PYTHON:-python3}"
PYTHON_EXECUTABLE="$(command -v "$PYTHON_EXECUTABLE")"
SCENE_DIR="${SCENE_DIR:-$ROOT/output/2F-DT-part01_zup}"
DESTINATION="${OUTPUT_DIR:-$SCENE_DIR/texture_optimization}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
case "${1-}" in
  --audit)
    shift
    exec "$PYTHON_EXECUTABLE" -m nb_code.audit_surface_topology \
      --scene "$SCENE_DIR/scene.glb" --parts chunk_007 chunk_006 chunk_008 chunk_009 \
      --output "$DESTINATION/topology_audit.json" "$@"
    ;;
  --full)
    shift
    exec "$PYTHON_EXECUTABLE" nb_code/full_scene_texture.py \
      --python "$PYTHON_EXECUTABLE" --scene-dir "$SCENE_DIR" \
      --output-dir "$DESTINATION/full" --connect-uv-seams --recover-subpixel-faces \
      --padding-pixels 0 --sample-chunk 100000 \
      --flat-surface-score-floor "${FLAT_SCORE_FLOOR:-1}" \
      --region-min-camera-coverage "${COVERAGE:-0.3}" \
      --region-max-normal-angle "${ANGLE:-20}" \
      --atlas-size "${ATLAS_SIZE:-4096}" --visibility-size "${VISIBILITY_SIZE:-1024}" "$@"
    ;;
  *)
    exec "$PYTHON_EXECUTABLE" nb_code/project_texture.py bake-region-view \
      --scene-dir "$SCENE_DIR" --output-dir "$DESTINATION/chunk_007" \
      --part-name chunk_007 --scene-frame glb-zup --connect-uv-seams --recover-subpixel-faces \
      --padding-pixels 0 --sample-chunk 100000 \
      --flat-surface-score-floor "${FLAT_SCORE_FLOOR:-1}" \
      --region-min-camera-coverage "${COVERAGE:-0.3}" \
      --region-max-normal-angle "${ANGLE:-20}" \
      --atlas-size "${ATLAS_SIZE:-4096}" --visibility-size "${VISIBILITY_SIZE:-1024}" "$@"
    ;;
esac
