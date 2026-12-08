#!/usr/bin/env bash
# 01 - 全场景区域一致纹理烘焙与合并
#
# 默认只处理已有的 output/2F-DT-part01_zup/scene.glb，不重新运行 GenRecon。
# 直接运行时按 chunk 顺序烘焙，验证后合并为一个多材质完整场景 GLB。
#
# 常用命令：
#   ./01_全场景区域一致纹理烘焙与合并.sh --dry-run
#   ./01_全场景区域一致纹理烘焙与合并.sh
#   ./01_全场景区域一致纹理烘焙与合并.sh --force

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_DEFAULT="/media/b/E28291088290E279/condadata/envs/genrecon/bin/python"
PYTHON_EXECUTABLE="${GENRECON_PYTHON:-$PYTHON_DEFAULT}"

if [[ ! -x "$PYTHON_EXECUTABLE" ]]; then
    echo "错误：genrecon Python 不存在或不可执行：$PYTHON_EXECUTABLE" >&2
    echo "可通过 GENRECON_PYTHON=/path/to/python 指定解释器。" >&2
    exit 1
fi

exec "$PYTHON_EXECUTABLE" \
    "$SCRIPT_DIR/nb_code/full_scene_texture.py" \
    --python "$PYTHON_EXECUTABLE" \
    "$@"
