#!/usr/bin/env bash
# 公开MIDI/3D-FRONT单房间流程验证，不是GenRecon原论文测试集复现。
# 使用未修改的官方源码；不接入我们的纹理、适配器或几何剔除。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:---help}"
if [[ "$ACTION" == --help || "$ACTION" == -h ]]; then
    printf '%s\n' \
      '用法: bash 13_GenRecon公开合成样例原版验证.sh {check|preview|run|depth}' \
      '这是8输入/3留出公开合成样例，不是论文复现；不能与米制论文表格直接比较。' \
      'check: 检查干净官方提交、输入划分和现有权重；不启动GPU推理。' \
      'preview: 显示原版推理命令；run: 在新目录运行原版；depth: 留出深度诊断。' \
      'OUTPUT_PATH: 默认output/front_midi_pilot_official_v2，已有结果不会覆盖。' \
      'DEPTH_OUTPUT: 默认results/genrecon_reproduction/front_pilot_depth_verified，不覆盖。' \
      'INPUT_PATH: 默认testdata/front_midi_pilot_input_verified，校验全部RGB/COLMAP哈希。' \
      'SOURCE_PATH: 默认/data/genrecon_research/datasets/3dfront_midi_pilot。' \
      'SEED: 默认42；改变种子请使用新OUTPUT_PATH。' \
      'PROJ_BATCH_VOXELS: 默认1024，仅为投影显存控制参数。' \
      'CUDA_VISIBLE_DEVICES: 默认0，原版推理为单GPU。' \
      'GENRECON_PYTHON: 默认项目.venv_strings/bin/python。' \
      '不要使用rerender图像替代原始render图像，不要将额外ceil.glb当作已验证GT。'
    exit 0
fi
if [[ "$ACTION" != check && "$ACTION" != preview && "$ACTION" != run && "$ACTION" != depth ]]; then
    printf '未知操作: %s\n' "$ACTION" >&2
    exit 2
fi

OFFICIAL="$ROOT/baselines/genrecon_official"
PYTHON="${GENRECON_PYTHON:-$ROOT/.venv_strings/bin/python}"
INPUT="${INPUT_PATH:-$ROOT/testdata/front_midi_pilot_input_verified}"
SOURCE="${SOURCE_PATH:-/data/genrecon_research/datasets/3dfront_midi_pilot}"
OUTPUT="${OUTPUT_PATH:-$ROOT/output/front_midi_pilot_official_v2}"
DEPTH_OUTPUT="${DEPTH_OUTPUT:-$ROOT/results/genrecon_reproduction/front_pilot_depth_verified}"
if [[ "$ACTION" == run && -e "$OUTPUT" ]]; then
    printf '拒绝覆盖已有结果，请设置新的OUTPUT_PATH: %s\n' "$OUTPUT" >&2
    exit 1
fi

# 首先记录原HOME下的只读模型缓存；扩展编译缓存放在工作区。
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
export HF_HUB_OFFLINE=1
export HOME="$ROOT/.cache/strings-runtime"
export ATTN_BACKEND=xformers
export SPARSE_ATTN_BACKEND=xformers
export SPARSE_CONV_BACKEND=flex_gemm
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PATH="$(dirname "$PYTHON"):$CUDA_HOME/bin:$PATH"

# 默认点清理保留。官方IphoneChunker不接受skip_point_cleaning参数。
COMMAND=("$PYTHON" "$OFFICIAL/reconstruct_scene.py" --mode Iphone
  --path "$INPUT" --output_path "$OUTPUT"
  --ss_ckpt "$ROOT/ckpts/ss/ckpts/sparse_structure.pt"
  --shape_ckpt "$ROOT/ckpts/shape/ckpts/shape_slat.pt"
  --tex_ckpt "$ROOT/ckpts/tex/ckpts/texture_slat.pt"
  --pipeline 512 --pipeline_config "$OFFICIAL/configs/pipelines/original.json"
  --num_imgs_per_scene 8 --seed "${SEED:-42}"
  --chunk_size_factor 1.11 --min_overlap_factor 4 --colmap_subdir colmap
  --proj_batch_voxels "${PROJ_BATCH_VOXELS:-1024}" --save_imgs)
if [[ "$ACTION" == preview ]]; then
    printf 'cd %q\n' "$OFFICIAL"
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi

"$PYTHON" -c '
import json, pathlib, subprocess, sys
repo, data, root = map(pathlib.Path, sys.argv[1:])
commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
assert commit == "eaf1468118d20469d17079a4a19737297d2ef87b", "Official commit changed"
assert not subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip(), "Official checkout is dirty"
sys.path.insert(0, str(root))
from nb_code.front_pilot_contract import verify_prepared_input
split = verify_prepared_input(data)
assert split["paper_reproduction"] is False, "This launcher is a pilot, not the paper harness"
assert split["train_indices"] == list(range(8)) and split["test_indices"] == [8, 9, 10], "Pilot split changed"
assert {p.name for p in (data / "rgb").iterdir()} == set(split["train"]), "Input RGB mismatch"
for stage, filename in [("ss", "sparse_structure.pt"), ("shape", "shape_slat.pt"), ("tex", "texture_slat.pt")]:
    assert (root / "ckpts" / stage / "ckpts" / filename).is_file(), "Checkpoint missing"
print("Verified clean upstream commit, 8 input / 3 held-out split and existing weights; not paper reproduction")
' "$OFFICIAL" "$INPUT" "$ROOT"
if [[ "$ACTION" == check ]]; then
    exit 0
fi
if [[ "$ACTION" == depth ]]; then
    cd "$ROOT"
    exec "$PYTHON" -m nb_code.evaluate_front_pilot_depth --source "$SOURCE" --input "$INPUT" \
      --mesh "$OUTPUT/mesh.ply" --output "$DEPTH_OUTPUT" --stride 4
fi
cd "$OFFICIAL"
exec "${COMMAND[@]}"
