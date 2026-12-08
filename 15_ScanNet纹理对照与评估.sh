#!/usr/bin/env bash
# Frozen-method A/B on one common exported mesh; no GT is used for texture decisions.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:---help}"
if [[ "$ACTION" == --help || "$ACTION" == -h ]]; then
    printf '%s\n' 'Usage: bash 15_ScanNet纹理对照与评估.sh {export|prepare|texture|render|metrics}' \
      'First complete script 14 run and geometry. Run these stages in the listed order.' \
      'Defaults: frozen text policy, typed proposals, all chunks, 2048 source atlases, 300000 faces/chunk.' \
      'All 27 held-out views rendered at 876x584; GT masks used only for scoring.' \
      'INPUT_PATH / OUTPUT_PATH / TEXTURE_PATH select frozen inputs and isolated model directories.' \
      'METRICS_PATH selects the geometry cache; RGB_OUTPUT_PATH selects a fresh RGB score directory.'
    exit 0
fi
PYTHON="${GENRECON_PYTHON:-$ROOT/.venv_strings/bin/python}"
INPUT="${INPUT_PATH:-$ROOT/testdata/scannetpp_09c1414f1b_8view_v1}"
BASELINE="${OUTPUT_PATH:-$ROOT/output/scannetpp_09c1414f1b_official8_v2}"
TEXTURE="${TEXTURE_PATH:-$ROOT/output/scannetpp_09c1414f1b_texture_inputs_v1}"
GEOMETRY="${METRICS_PATH:-$ROOT/results/scannetpp_09c1414f1b/original_geometry_v1}"
RGB_OUTPUT="${RGB_OUTPUT_PATH:-$ROOT/results/scannetpp_09c1414f1b/rgb_ab_v1}"
METHOD="$TEXTURE/method_v1"
export HOME="$ROOT/.cache/strings-runtime"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PATH="$(dirname "$PYTHON"):$CUDA_HOME/bin:$PATH"
cd "$ROOT"
mapfile -t PARTS < <("$PYTHON" -c 'import json,sys; print("\n".join("chunk_%03d" % c["index"] for c in json.load(open(sys.argv[1]))["chunks"]))' "$BASELINE/chunk_transforms.json")
case "$ACTION" in
    export)
        [[ ! -e "$BASELINE/glb_preview/scene.glb" ]] || { printf 'Existing GLB; use a new OUTPUT_PATH.\n' >&2; exit 1; }
        "$PYTHON" -u chunked_to_glb.py --inputs "$BASELINE/to_glb_inputs.pt" --chunk_inputs "$BASELINE/chunk_inputs.pt" \
          --output_dir "$BASELINE/glb_preview" --texture_size 2048 --simplify_threshold 300000 --skip_fill_holes --skip_remesh
        test -s "$BASELINE/glb_preview/scene.glb"
        ;;
    prepare)
        "$PYTHON" -m nb_code.scannetpp_pilot texture --input "$INPUT" --baseline "$BASELINE" --output "$TEXTURE"
        "$PYTHON" -m nb_code.detect_texture_details_v2 --scene-dir "$TEXTURE" --output "$TEXTURE/input_detections.json"
        ;;
    texture)
        for STAGE in collect refine; do
            "$PYTHON" -u -m nb_code.optimize_texture_batch --scene-dir "$TEXTURE" --detections "$TEXTURE/input_detections.json" \
              --output-root "$METHOD" --parts "${PARTS[@]}" --proposal-policy typed --policy text --surface-seed text --stage "$STAGE"
        done
        "$PYTHON" -u -m nb_code.finalize_texture_scene --scene-dir "$TEXTURE" --root "$METHOD" --parts "${PARTS[@]}" --skip-preview
        "$PYTHON" -u -m nb_code.merge_photo_scene --finalization "$METHOD/finalization_photo_v4.json" --output "$METHOD/scene_photo_native.glb"
        ;;
    render)
        mapfile -t INDICES < <("$PYTHON" -c 'import json,sys; print("\n".join(map(str,range(len(json.load(open(sys.argv[1]))["test_cameras"])))))' "$INPUT/split_manifest.json")
        "$PYTHON" -u -m nb_code.render_strings_glb --glb "$BASELINE/glb_preview/scene.glb" --manifest "$INPUT/split_manifest.json" \
          --output "$BASELINE/heldout_rgb_v1" --indices "${INDICES[@]}" --max-side 876 --label 'original GenRecon'
        "$PYTHON" -u -m nb_code.render_strings_glb --glb "$METHOD/scene_photo_native.glb" --manifest "$INPUT/split_manifest.json" \
          --output "$METHOD/heldout_rgb_v1" --indices "${INDICES[@]}" --max-side 876 --label 'frozen text texture method'
        "$PYTHON" -m nb_code.compare_strings_previews --baseline "$BASELINE/heldout_rgb_v1" --method "$METHOD/heldout_rgb_v1" --output "$METHOD/comparison_rgb_v1"
        ;;
    metrics)
        "$PYTHON" -u -m nb_code.evaluate_scannetpp_rgb --input "$INPUT" --geometry "$GEOMETRY" \
          --baseline "$BASELINE/heldout_rgb_v1" --method "$METHOD/heldout_rgb_v1" \
          --baseline-glb "$BASELINE/glb_preview/scene.glb" --method-glb "$METHOD/scene_photo_native.glb" \
          --output "$RGB_OUTPUT"
        ;;
    *) printf 'Unknown action: %s\n' "$ACTION" >&2; exit 2 ;;
esac
