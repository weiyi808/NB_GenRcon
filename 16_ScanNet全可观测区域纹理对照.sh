#!/usr/bin/env bash
# Fixed eight inputs; select every feasible atomic region, not only text.
# Unseen/unsafe regions retain the original material. No model training.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
ACTION="${1:-all}"
PYTHON="${GENRECON_PYTHON:-$ROOT/.venv_strings/bin/python}"
INPUT="${INPUT_PATH:-$ROOT/testdata/scannetpp_09c1414f1b_8view_v1}"
SCENE="${TEXTURE_PATH:-$ROOT/output/scannetpp_09c1414f1b_texture_inputs_v1}"
REFERENCE="${REFERENCE_PATH:-$SCENE/method_v1}"
BASELINE="${OUTPUT_PATH:-$ROOT/output/scannetpp_09c1414f1b_official8_v2}"
RUN="${RUN_PATH:-$ROOT/output/scannetpp_09c1414f1b_all_observed_20261208}"
GEOMETRY="${METRICS_PATH:-$ROOT/results/scannetpp_09c1414f1b/original_geometry_v1}"
SCORES="${RGB_OUTPUT_PATH:-$ROOT/results/scannetpp_09c1414f1b/rgb_all_observed_20261208}"
export HOME="$ROOT/.cache/strings-runtime"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PATH="$(dirname "$PYTHON"):$CUDA_HOME/bin:$PATH"

texture() {
    "$PYTHON" -u -m nb_code.all_observed_texture --scene-dir "$SCENE" \
      --reference "$REFERENCE" --input "$INPUT" --output "$RUN"
}
render() {
    mapfile -t INDICES < <("$PYTHON" -c 'import json,sys; print("\n".join(map(str,range(len(json.load(open(sys.argv[1]))["test_cameras"])))))' "$INPUT/split_manifest.json")
    "$PYTHON" -u -m nb_code.render_strings_glb --glb "$RUN/scene_photo_native.glb" \
      --manifest "$INPUT/split_manifest.json" --output "$RUN/heldout_rgb_v1" \
      --indices "${INDICES[@]}" --max-side 876 --label 'all observed atomic regions'
    "$PYTHON" -m nb_code.compare_strings_previews --baseline "$BASELINE/heldout_rgb_v1" \
      --method "$RUN/heldout_rgb_v1" --output "$RUN/comparison_rgb_v1"
}
metrics() {
    "$PYTHON" -u -m nb_code.evaluate_scannetpp_rgb --input "$INPUT" --geometry "$GEOMETRY" \
      --baseline "$BASELINE/heldout_rgb_v1" --method "$RUN/heldout_rgb_v1" \
      --baseline-glb "$BASELINE/glb_preview/scene.glb" --method-glb "$RUN/scene_photo_native.glb" --output "$SCORES"
}
case "$ACTION" in
    all) texture; render; metrics ;;
    texture) texture ;;
    render) render ;;
    metrics) metrics ;;
    -h|--help)
        printf '%s\n' 'Usage: bash 16_ScanNet全可观测区域纹理对照.sh [all|texture|render|metrics]' \
          'Default all: frozen cache selection, guarded photo export, merge, 27 test views, RGB metrics.' \
          'Texture stage requires a fresh RUN_PATH. Old results are never overwritten.' \
          'RUN_PATH / RGB_OUTPUT_PATH: isolated model and evaluation output directories.' \
          'TEXTURE_PATH / REFERENCE_PATH: existing eight-camera bundle and verified cached method.' \
          'OUTPUT_PATH / INPUT_PATH / METRICS_PATH: original baseline, frozen split, GT geometry cache.' \
          'No threshold search. Existing atomic partition and exact-ray/0.25-pixel export guards remain fixed.'
        ;;
    *) printf 'Unknown action: %s\n' "$ACTION" >&2; exit 2 ;;
esac
