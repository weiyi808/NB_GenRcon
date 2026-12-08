#!/usr/bin/env bash
# Run an unchanged upstream baseline with eight frozen DSLR inputs and released COLMAP.
# Scan GT is evaluation-only. This is not the paper's verified 25-scene protocol.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:---help}"
if [[ "$ACTION" == --help || "$ACTION" == -h ]]; then
    printf '%s\n' 'Usage: bash 14_ScanNet单场景原版评估.sh {check|preview|run|geometry}' \
      'INPUT_PATH / OUTPUT_PATH / METRICS_PATH: use new output paths to repeat.' \
      'SEED=42; PROJ_BATCH_VOXELS=1024; CUDA_VISIBLE_DEVICES=0; GENRECON_PYTHON=.venv_strings/bin/python.' \
      'Fixed 8 RGB inputs; all 27 official test views for evaluation. Released full-view COLMAP prior is disclosed.'
    exit 0
fi
PYTHON="${GENRECON_PYTHON:-$ROOT/.venv_strings/bin/python}"
OFFICIAL="$ROOT/baselines/genrecon_official"
INPUT="${INPUT_PATH:-$ROOT/testdata/scannetpp_09c1414f1b_8view_v1}"
OUTPUT="${OUTPUT_PATH:-$ROOT/output/scannetpp_09c1414f1b_official8_v2}"
METRICS="${METRICS_PATH:-$ROOT/results/scannetpp_09c1414f1b/original_geometry_v1}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
export HF_HUB_OFFLINE=1
export HOME="$ROOT/.cache/strings-runtime"
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers SPARSE_CONV_BACKEND=flex_gemm
# Large joint texture decode otherwise fragments the 24 GiB A5000 allocator.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PATH="$(dirname "$PYTHON"):$CUDA_HOME/bin:$PATH"
COMMAND=("$PYTHON" -u "$OFFICIAL/reconstruct_scene.py" --mode Scannet_colmap
  --path "$INPUT" --output_path "$OUTPUT"
  --ss_ckpt "$ROOT/ckpts/ss/ckpts/sparse_structure.pt"
  --shape_ckpt "$ROOT/ckpts/shape/ckpts/shape_slat.pt"
  --tex_ckpt "$ROOT/ckpts/tex/ckpts/texture_slat.pt"
  --pipeline 512 --pipeline_config "$OFFICIAL/configs/pipelines/original.json"
  --num_imgs_per_scene 8 --seed "${SEED:-42}" --chunk_size_factor 1.11
  --min_overlap_factor 4 --proj_batch_voxels "${PROJ_BATCH_VOXELS:-1024}" --save_imgs)
cd "$ROOT"
if [[ "$ACTION" == preview ]]; then
    printf 'cd %q\n' "$OFFICIAL"
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
if [[ "$ACTION" != check && "$ACTION" != run && "$ACTION" != geometry ]]; then
    printf 'Unknown action: %s\n' "$ACTION" >&2
    exit 2
fi
"$PYTHON" -c '
import pathlib, subprocess, sys
root, official, data = map(pathlib.Path, sys.argv[1:])
assert subprocess.check_output(["git", "-C", str(official), "rev-parse", "HEAD"],text=True).strip() == "eaf1468118d20469d17079a4a19737297d2ef87b"
assert not subprocess.check_output(["git", "-C", str(official), "status", "--porcelain"],text=True).strip()
sys.path.insert(0, str(root))
from nb_code.scannetpp_pilot import verify_input
d = verify_input(data)
print("Verified unchanged native source and frozen inputs:", len(d["train"]), "input /", len(d["test"]), "test views")
' "$ROOT" "$OFFICIAL" "$INPUT"
if [[ "$ACTION" == check ]]; then
    exit 0
elif [[ "$ACTION" == geometry ]]; then
    exec "$PYTHON" -m nb_code.evaluate_scannetpp_geometry --input "$INPUT" --mesh "$OUTPUT/mesh.ply" --output "$METRICS"
fi
if [[ -e "$OUTPUT" ]]; then
    printf 'Refusing to overwrite: %s\n' "$OUTPUT" >&2
    exit 1
fi
cd "$OFFICIAL"
exec "${COMMAND[@]}"
