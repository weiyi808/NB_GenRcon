#!/usr/bin/env bash
# STRinGS books 原始 GenRecon 重建，不执行我们的纹理改进。
# 首次用 32 个裁剪条件视角验证流程；这不是完整预算的论文实验。
# 全部训练照片：NUM_IMGS_PER_SCENE=999 OUTPUT_PATH=output/books_all bash "$0" run
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:---help}"
if [[ "$ACTION" == "--help" || "$ACTION" == "-h" ]]; then
    printf '%s\n' \
      '用法: bash 12_STRinGS完整场景重建.sh {preview|check|run|glb|preview-glb}' \
      'preview: 只显示推理命令；check: 检查输入、权重与运行环境。' \
      'run: 原始 GenRecon 推理；glb: 将已有推理结果烘焙为 GLB。' \
      'preview-glb: 独立轻量全场景GLB，不覆盖原网格或高精度导出。' \
      'GENRECON_PYTHON: Python 路径，优先 .venv_strings，其次 .venv。' \
      'INPUT_PATH: 已隔离测试图且 Z-up 对齐的输入目录。' \
      'OUTPUT_PATH: 输出目录；不同预算请使用不同目录。' \
      'NUM_IMGS_PER_SCENE: 默认32，为裁剪条件视角数而非原始照片数。' \
      '设999使用训练照片的全部裁剪视角，绝不加入测试照片。' \
      'PROJ_BATCH_VOXELS: 默认1024；调小以降低投影峰值显存。' \
      'CUDA_VISIBLE_DEVICES: 默认0；当前推理是单GPU，不自动使用双卡。' \
      'TEXTURE_SIZE: GLB纹理尺寸，默认4096；预览默认2048。' \
      'SIMPLIFY_THRESHOLD: 导出简化目标，默认2000000；预览100000。' \
      '预览跳过额外重网格化，只用于检查画面；SEED: 默认42。'
    exit 0
fi
cd "$ROOT"
DEFAULT_PYTHON="$ROOT/.venv/bin/python"
if [[ -x "$ROOT/.venv_strings/bin/python" ]]; then
    DEFAULT_PYTHON="$ROOT/.venv_strings/bin/python"
fi
PYTHON="${GENRECON_PYTHON:-$DEFAULT_PYTHON}"
INPUT="${INPUT_PATH:-$ROOT/testdata/strings360_books_train_zup}"
OUTPUT="${OUTPUT_PATH:-$ROOT/output/strings360_books_genrecon_smoke}"
NUM_IMAGES="${NUM_IMGS_PER_SCENE:-32}"

# 独立扩展缓存和离线模型缓存，不读取或复制账号凭据。
DEFAULT_HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub"
if [[ -d "$ROOT/hf_cache" ]]; then
    DEFAULT_HF_CACHE="$ROOT/hf_cache"
fi
export HOME="${GENRECON_RUNTIME_HOME:-$ROOT/.cache/strings-runtime}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$DEFAULT_HF_CACHE}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export ATTN_BACKEND=xformers
export SPARSE_ATTN_BACKEND=xformers
export SPARSE_CONV_BACKEND=flex_gemm
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
DEFAULT_CUDA=/usr/local/cuda-12.2
if [[ -x /usr/local/cuda-12.6/bin/nvcc ]]; then
    DEFAULT_CUDA=/usr/local/cuda-12.6
fi
export CUDA_HOME="${CUDA_HOME:-$DEFAULT_CUDA}"
export PATH="$(dirname "$PYTHON"):$CUDA_HOME/bin:$PATH"

COMMAND=("$PYTHON" reconstruct_scene.py --mode Iphone --path "$INPUT"
  --output_path "$OUTPUT" --colmap_subdir colmap
  --ss_ckpt ckpts/ss/ckpts/sparse_structure.pt
  --shape_ckpt ckpts/shape/ckpts/shape_slat.pt
  --tex_ckpt ckpts/tex/ckpts/texture_slat.pt
  --pipeline 512 --pipeline_config configs/pipelines/original.json
  --num_imgs_per_scene "$NUM_IMAGES" --seed "${SEED:-42}"
  --proj_batch_voxels "${PROJ_BATCH_VOXELS:-1024}"
  --chunk_size_factor 1.08 --min_overlap_factor 4
  --skip_point_cleaning --save_imgs)

if [[ "$ACTION" == preview ]]; then
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi
if [[ "$ACTION" != check && "$ACTION" != run && "$ACTION" != glb && "$ACTION" != preview-glb ]]; then
    printf '未知操作: %s\n' "$ACTION" >&2
    exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
    printf 'Python 不可用: %s\n' "$PYTHON" >&2
    exit 1
fi
mkdir -p "$HOME"
if [[ "$ACTION" == glb || "$ACTION" == preview-glb ]]; then
    GLB_OUTPUT="$OUTPUT"
    SIZE="${TEXTURE_SIZE:-4096}"
    EXTRA=(--simplify_threshold "${SIMPLIFY_THRESHOLD:-2000000}")
    if [[ "$ACTION" == preview-glb ]]; then
        GLB_OUTPUT="$OUTPUT/glb_preview"
        SIZE="${TEXTURE_SIZE:-2048}"
        EXTRA=(--simplify_threshold "${SIMPLIFY_THRESHOLD:-100000}" --skip_remesh)
    fi
    if [[ -e "$GLB_OUTPUT/scene.glb" ]]; then
        printf '拒绝覆盖已有 GLB，请使用新的输出目录: %s\n' "$GLB_OUTPUT/scene.glb" >&2
        exit 1
    fi
    "$PYTHON" chunked_to_glb.py --inputs "$OUTPUT/to_glb_inputs.pt" \
      --chunk_inputs "$OUTPUT/chunk_inputs.pt" --output_dir "$GLB_OUTPUT" \
      --texture_size "$SIZE" "${EXTRA[@]}"
    if [[ ! -s "$GLB_OUTPUT/scene.glb" ]]; then
        printf '导出未生成 GLB，请检查日志: %s\n' "$GLB_OUTPUT/scene.glb" >&2
        exit 1
    fi
    exit 0
fi

# 输入必须由 prepare_strings_scene 生成；元数据检查不读取测试照片RGB。
"$PYTHON" -c '
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
m = json.loads((p / "split_manifest.json").read_text())
assert not set(m["train"]) & set(m["test"]), "train/test overlap"
assert {x.name for x in (p / "rgb").iterdir()} == set(m["train"]), "RGB directory mismatch"
assert "aligned to +Z" in m["coordinate_protocol"], "Use Z-up prepared input"
print("Input:", len(m["train"]), "training photos;", len(m["test"]), "held out")
' "$INPUT"
for path in ckpts/ss/config.json ckpts/shape/config.json ckpts/tex/config.json \
  ckpts/ss/ckpts/sparse_structure.pt ckpts/shape/ckpts/shape_slat.pt \
  ckpts/tex/ckpts/texture_slat.pt; do
    if [[ ! -s "$path" ]]; then
        printf '缺少权重或配置: %s\n' "$path" >&2
        exit 1
    fi
done
"$PYTHON" -c 'import reconstruct_scene, torch; assert torch.cuda.is_available(); print("CUDA:", torch.cuda.get_device_name(0))'
if [[ "$ACTION" == check ]]; then
    exit 0
fi
if [[ -e "$OUTPUT" ]]; then
    printf '拒绝覆盖已有输出，请设置新的 OUTPUT_PATH: %s\n' "$OUTPUT" >&2
    exit 1
fi
exec "${COMMAND[@]}"
