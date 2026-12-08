# 07：区域完整性联合纹理实验

## 范围

这是 S0–S2 开发入口，不训练网络，不覆盖旧 GLB，不宣称已解决所有碎片。

主要变化：

1. 增加可冻结的视角/先验来源协议，旧开发场景不能伪装成新测试。
2. 原始 mesh 物理邻接与可选 `clean_points.ply` 法线提示构建表面；只调整分组，不改顶点、三角面或 UV。
3. 输入照片预测文字/边缘区域，投影后构建原子区域；检测缓存不保存识别文字，不使用测试 GT。
4. 将保留先验作为标签 0，与各相机一起优化，而不是固定替换掩码后只平滑相机。
5. 候选在全部已表示核心采样点有效才可选；最终检查失败时整组拒绝并重新求解，不逐像素回退打洞。
6. 可见性使用整个原场景，而非仅选中 chunk 的自遮挡。

当前收益项仍为明确标注的锐度增益启发式。S3 对应风险估计、真实整词指标、外部强基线和新终测尚未在此入口完成。

## 使用

```bash
# CPU：生成输入预测，现有缓存按图像摘要和配置复用。
bash 07_区域完整性联合纹理实验.sh detect

# 在原有可用 CUDA/nvdiffrast 环境：默认所有 52 张输入照片，默认 chunk007。
GENRECON_RESEARCH_PYTHON=/path/to/cuda-env/bin/python \
  bash 07_区域完整性联合纹理实验.sh run

# 只做 PNG 和分组，不导出 GLB。
GENRECON_JOINT_OUTPUT=output/2F-DT-part01_zup/joint_v2_png_trial \
GENRECON_RESEARCH_PYTHON=/path/to/cuda-env/bin/python \
  bash 07_区域完整性联合纹理实验.sh run --no-glb

# 审查本次协议，并附上已有受控试验的参考 OCR 审计。
bash 07_区域完整性联合纹理实验.sh audit \
  --pilot output/reliability_research/pilot_v2_256_ocr
```

可设置：`GENRECON_SCENE_DIR`、`GENRECON_PART`、`GENRECON_DETECTIONS`、`GENRECON_JOINT_OUTPUT`、`GENRECON_RESEARCH_PYTHON`。

本轮已经运行并取回的规范结果位于 `output/2F-DT-part01_zup/joint_v2_s0_s2/chunk007_s0_s2_1024/`，当前视觉验收未通过。优先阅读该目录 README 和 `docs/texture_joint_v2_s0_s2_status.md`，不要将其当作新的最佳结果。

本机临时 Python 仅具备 CPU 研究依赖，不能直接做 CUDA 光栅。当前已验证的服务器复用命令为：

```bash
ssh ps@172.20.2.240 \
 'env GENRECON_RESEARCH_PYTHON=/home/ps/codespace_bnb/genrecon_texture_optimization/.venv/bin/python \
 GENRECON_SCENE_DIR=/home/ps/codespace_bnb/genrecon_texture_optimization/data \
 GENRECON_JOINT_OUTPUT=/home/ps/codespace_bnb/genrecon_texture_optimization/output/joint_v2_s0_s2/chunk007_s0_s2_1024 \
 bash /home/ps/codespace_bnb/genrecon_texture_optimization/07_区域完整性联合纹理实验.sh run'
```

对参数做新实验时改 `GENRECON_JOINT_OUTPUT`。尤其改变纹理分辨率时，不应与旧结果直接归因为方法差异。

## 重要参数

| 参数 | 默认值 | 功能和限制 |
| --- | --- | --- |
| `--atlas-size` | 1024 | 开发用输出纹理分辨率，不是模型精度；比较时使用相同分辨率的 `original_working.png` |
| `--visibility-size` | 1024 | 全场景可见性光栅尺寸，不改变原图颜色采样分辨率 |
| `--cell-size` | 0.15 | 原世界单位下的背景网格尺度；输入细节核心不按此网格拆分，单位必须与原场景一致 |
| `--smoothness` | 0.001 | 归一化原子邻接图的 Potts 权重；更大不一定更好，可能提高整体回退 |
| `--depth-rtol` | 1e-5 | 全场景平面深度相对一致性容差；不是覆盖率阈值，不应靠放宽它消除回退 |
| `--points-frame` | original-world | 点云坐标系；若点云实际为 GLB z-up，应明确设为 glb-zup |
| `--cameras` | 全部 | 仅做选相机消融时指定，例如 `--cameras 26`，不能混用既有缓存 |
| `--no-glb` | 关闭 | 开启后只输出 PNG、缓存和诊断，便于快速检查 |

## 看哪些文件

- `joint_atlas.png`：联合决策纹理；应与 `original_working.png` 比较，而不是不同分辨率的原图。
- `chunk_007_joint_v2.glb`：单 chunk 独立预览，原始几何/UV 保留；不会覆盖全场景结果。
- `replacement_support.png`：白色为替换，黑色为保留或未覆盖。
- `source_regions.png`：不同颜色为不同相机，深灰为先验；判断字内混用与边界。
- `regions_and_decisions.npz`：物理原子区域、标签、候选可行性、能量和采样映射。
- `candidates/camera_XXX/`：保留每个输入相机的颜色、有效性和收益证据，附输入/配置/代码摘要。
- `report.json`：实际覆盖、点云支持、未表示面、能量轨迹、几何/UV 检查与限制。

完成目录重跑会验证输入、配置、代码与输出摘要后复用。配置或代码改变时需要新输出目录，不静默重用旧缓存。中途未完成时，同版本输入允许复用已完成的相机缓存。

## 仍然可能失败的原因

- 区域完整性只保证当前 UV 光栅已表示采样点的标签一致，不证明连续表面或每个真实单词完整。未表示的微小面必须在报告中列出。
- 输入检测错误、同词分成多个物理不连通区域、重复图案和共同位姿偏差仍可能造成错误分组。
- 全场景深度检查不能排除同一平面上的切向错位。
- 整组拒绝可能使文字回退更严重；不能把碎片数下降单独称为改善。
- 没有曝光校正，区域之间仍可能存在颜色/接缝差异。
- 原始先验生成时用过全部照片，所以当前 007 是开发诊断，不是严格保留视角成绩。

## 依赖与发布注意

CPU 需要 numpy、scipy、OpenCV、Pillow、trimesh；输入文字检测增加 rapidocr_onnxruntime；真实运行需要现有 torch/nvdiffrast CUDA 环境。联合优化使用 PyMaxflow 1.3.2 的浮点 min-cut。其为独立 GPL 依赖，公开分发或商用前须核对兼容性，论文中按其要求引用底层求解工作；没有修改仓库原有许可证。参见 [官方代码](https://github.com/pmneila/PyMaxflow) 和 [官方接口文档](https://pmneila.github.io/PyMaxflow/maxflow.html)。
