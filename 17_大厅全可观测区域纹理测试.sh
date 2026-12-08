#!/usr/bin/env bash
# Original hall geometry, all supplied cameras; conditioning diagnostics only.
# Fresh ray caches avoid stale absolute paths in historical remote experiments.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
ACTION="${1:-all}"
PYTHON="${GENRECON_PYTHON:-$ROOT/.venv_strings/bin/python}"
SCENE="${GENRECON_SCENE_DIR:-$ROOT/output/2F-DT-part01_zup}"
RUN="${RUN_PATH:-$SCENE/hall_all_observed_20261208}"
DETECTIONS="${GENRECON_DETECTIONS:-$SCENE/joint_v2_input_detections.json}"
SIZE="${RENDER_SIZE:-1024}"
export HOME="$ROOT/.cache/strings-runtime"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PATH="$(dirname "$PYTHON"):$CUDA_HOME/bin:$PATH"

parts() {
    mapfile -t PARTS < <("$PYTHON" -c 'import json,sys; print("\n".join("chunk_%03d" % c["index"] for c in json.load(open(sys.argv[1]))["chunks"]))' "$SCENE/chunk_transforms.json")
}
prepare() {
    "$PYTHON" -c 'import shutil,sys; f=shutil.disk_usage(sys.argv[1]).free; print("Free GiB:",round(f/2**30,2)); assert f>10*2**30,"At least 10 GiB free required"' "$ROOT"
    "$PYTHON" -m nb_code.prepare_local_texture --scene-dir "$SCENE" --output "$RUN/camera_manifest.json"
}
reference() {
    "$PYTHON" -m nb_code.prepare_local_texture --scene-dir "$SCENE" --verify-manifest "$RUN/camera_manifest.json"
    parts
    "$PYTHON" -u -m nb_code.optimize_texture_batch --scene-dir "$SCENE" --detections "$DETECTIONS" \
      --output-root "$RUN/reference" --parts "${PARTS[@]}" --stage "$1" \
      --proposal-policy typed --policy all --surface-seed detail --device cuda:0
}
texture() {
    "$PYTHON" -m nb_code.prepare_local_texture --scene-dir "$SCENE" --verify-manifest "$RUN/camera_manifest.json"
    "$PYTHON" -u -m nb_code.all_observed_texture --scene-dir "$SCENE" \
      --reference "$RUN/reference" --output "$RUN/model" --local-scene --binary-merge
}
merge() {
    "$PYTHON" -u -m nb_code.merge_photo_scene_binary --finalization "$RUN/model/finalization.json" \
      --output "$RUN/model/scene_photo_native.glb"
}
render() {
    mapfile -t INDICES < <("$PYTHON" -c 'import json,sys; print("\n".join(map(str,range(len(json.load(open(sys.argv[1]))["input_cameras"])))))' "$RUN/camera_manifest.json")
    "$PYTHON" -u -m nb_code.render_strings_glb --glb "$SCENE/scene.glb" \
      --manifest "$RUN/camera_manifest.json" --output "$RUN/original_render" --conditioning-views --source-scene "$SCENE" \
      --indices "${INDICES[@]}" --max-side "$SIZE" --label 'original hall GenRecon'
    "$PYTHON" -u -m nb_code.render_strings_glb --glb "$RUN/model/scene_photo_native.glb" \
      --manifest "$RUN/camera_manifest.json" --output "$RUN/model/input_rgb_v1" --conditioning-views --source-scene "$SCENE" \
      --indices "${INDICES[@]}" --max-side "$SIZE" --label 'all observed atomic regions'
    "$PYTHON" -m nb_code.compare_strings_previews --baseline "$RUN/original_render" \
      --method "$RUN/model/input_rgb_v1" --output "$RUN/comparison" \
      --reference-label 'conditioning input (not held out)' --method-label 'all observed atomic regions'
}
metrics() {
    "$PYTHON" -u -m nb_code.evaluate_strings_metrics --manifest "$RUN/camera_manifest.json" \
      --baseline "$RUN/original_render" --method "$RUN/model/input_rgb_v1" \
      --baseline-glb "$SCENE/scene.glb" --method-glb "$RUN/model/scene_photo_native.glb" \
      --output "$RUN/metrics" --max-side "$SIZE" --conditioning-views --source-scene "$SCENE" \
      --scope 'Own hall 2F-DT-part01_zup; input-view diagnostics only'
}
case "$ACTION" in
    all) prepare; reference collect; reference refine; texture; render; metrics ;;
    prepare) prepare ;;
    collect|refine) reference "$ACTION" ;;
    texture) texture ;;
    merge) merge ;;
    render) render ;;
    metrics) metrics ;;
    -h|--help)
        printf '%s\n' 'Usage: bash 17_大厅全可观测区域纹理测试.sh [all|prepare|collect|refine|texture|merge|render|metrics]' \
          'All original chunks and all supplied input photos. No geometry reconstruction or network training.' \
          'RUN_PATH: new immutable output directory; use a fresh name for another complete run.' \
          'GENRECON_SCENE_DIR / GENRECON_DETECTIONS: original scene and input-only detection cache.' \
          'RENDER_SIZE: diagnostic render side length, default 1024; keep fixed for comparison.' \
          'GENRECON_PYTHON / CUDA_VISIBLE_DEVICES: existing environment and local GPU.' \
          'Caches use the established 1024 atlas/ray settings and 0.25-pixel native export guard.' \
          'merge: recover complete native exports with byte-preserving bounded-memory GLB assembly.' \
          'Scores are conditioning-view diagnostics, never independent held-out or official paper results.'
        ;;
    *) printf 'Unknown action: %s\n' "$ACTION" >&2; exit 2 ;;
esac
