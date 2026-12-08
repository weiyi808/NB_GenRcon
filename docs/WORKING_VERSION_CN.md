# 当前可用版本使用说明

## 1. 本版本做什么

输入正确的 GenRecon 网格、原始照片和相机标定，保持三角面空间位置不变，通过全场景射线可见性、原子区域选图和照片原生 UV 导出，为可靠可观测表面替换纹理；不可靠区域保留原纹理。最后以低内存的二进制拼接方式合并完整 GLB。

当前主入口是 `17_大厅全可观测区域纹理测试.sh`。它调用多个内部步骤，不是单阶段训练网络。`01` 至 `16` 及其他训练脚本主要保存历史方案或公共数据实验，不应直接替代当前大厅流程。

## 2. 获取代码与环境

```bash
git clone --recursive https://github.com/weiyi808/NB_GenRcon.git
cd NB_GenRcon
```

如果只做纹理后处理，不需要重新下载 GenRecon 权重或训练模型；但需要一个已经能运行 CUDA/nvdiffrast 的 Python 环境。完整重建的安装、权重和输入模式见根目录 README 的上游说明，`infer_genrecon.sh` 中的机器路径也需要自行修改。

当前实测纹理环境使用 PyTorch 2.7.1、torchvision 0.22.1、nvdiffrast 0.4.0、CUDA toolkit 12.6。其他包的版本快照见 `docs/texture_environment_versions.txt`；它是已安装版本记录，不代表已经验证过从空环境自动安装。

纹理相关依赖包括：NumPy、trimesh、Pillow、OpenCV、SciPy、embreex、PyMaxflow、rapidocr-onnxruntime、pygltflib；渲染评测还使用 lpips 和 scikit-image。CUDA 扩展需与本机 PyTorch/CUDA 匹配，按上游安装说明安装 nvdiffrast，不能仅安装纯 Python 包就认为环境齐备。

已有上述环境时，先激活它，再指定脚本使用的解释器：

```bash
conda activate genrecon  # 替换为你的实际环境名
export GENRECON_PYTHON="$(command -v python)"
export CUDA_HOME=/usr/local/cuda-12.6  # 按本机修改
export CUDA_VISIBLE_DEVICES=0
"$GENRECON_PYTHON" -c 'import torch,nvdiffrast.torch,trimesh,cv2,embreex; print("CUDA available:",torch.cuda.is_available())'
```

不设置 `GENRECON_PYTHON` 时，17 脚本默认使用项目内 `.venv_strings/bin/python`。该环境目录不上传，需要自己创建或改用已有环境。

## 3. 准备输入

以已验证的大厅为例：

```text
output/2F-DT-part01_zup/
  scene.glb                 原始正确几何，不是 _colmap 版本
  cameras.json              输入照片路径、归一化内参、extrinsics_c0
  chunk_transforms.json     chunks 与 M_original_to_chunk
  clean_points.ply           可选表面先验，坐标系需与程序预期一致
```

照片可以放在其他目录，但 `cameras.json` 中每个 `scene[].img_path` 必须可访问；相对路径相对于 `cameras.json` 所在目录解析。搬到新机器后，可以把照片复制到场景目录的 `rgb/`，运行：

```bash
"$GENRECON_PYTHON" -m nb_code.relocate_texture_cameras --scene-dir /你的场景目录
```

该工具按原照片文件名映射到 `rgb/`，备份原相机文件，不改变内外参。必须在冻结本次运行 manifest 前完成迁移。不能通过修改坐标系或切换几何来修复图片路径。

默认点云坐标预期为 original-world；不要仅凭文件名中的 zup 推断点云坐标。若接入不同坐标系的点云，需要显式核对并使用底层工具的坐标参数。

## 4. 完整从头运行

以下所有命令均在项目根目录执行：

```bash
export GENRECON_SCENE_DIR="$PWD/output/2F-DT-part01_zup"
export GENRECON_DETECTIONS="$GENRECON_SCENE_DIR/joint_v2_input_detections.json"
export RUN_PATH="$GENRECON_SCENE_DIR/texture_run_$(date +%Y%m%d_%H%M%S)"

# 输入照片中的文字/细节候选，只用于输入侧提议，不使用测试文字 GT。
"$GENRECON_PYTHON" -m nb_code.detect_texture_details_v2 \
  --scene-dir "$GENRECON_SCENE_DIR" --output "$GENRECON_DETECTIONS"

# 冻结输入、采集证据、区域细化、选图与导出合并、渲染和指标。
bash 17_大厅全可观测区域纹理测试.sh all
```

不要重复使用已完成运行的 `RUN_PATH` 从头执行 `all`；manifest 和最终纹理输出有不可覆盖检查，新实验使用新目录。不要删除已经有效的大厅结果来重跑。

场景很大时完整流程会较慢。脚本会检查至少 10 GiB 可用磁盘空间，但这不是完整任务资源需求的保证：还需要足够主内存、显存和额外输出空间。52 张照片、1713 万面大厅不应按小模型的耗时估计。

## 5. 只生成纹理和完整模型

设置好第 4 节变量并生成检测缓存后，运行以下步骤，不执行昂贵的渲染和指标：

```bash
bash 17_大厅全可观测区域纹理测试.sh prepare
bash 17_大厅全可观测区域纹理测试.sh collect
bash 17_大厅全可观测区域纹理测试.sh refine
bash 17_大厅全可观测区域纹理测试.sh texture
```

`texture` 已包含最终合并，通常不需要再次运行 `merge`。`merge` 是分块导出已全部完成、但最终合并尚未成功时的恢复入口；最终 GLB 已存在时不会直接覆盖它。不要把所有阶段都当作可无条件重复执行的断点续跑。

稍后评测：

```bash
RENDER_SIZE=1024 bash 17_大厅全可观测区域纹理测试.sh render
RENDER_SIZE=1024 bash 17_大厅全可观测区域纹理测试.sh metrics
```

同一对比实验保持相同分辨率。运行间保持 `GENRECON_SCENE_DIR`、`GENRECON_DETECTIONS`、`RUN_PATH` 和输入文件不变。输入路径或内容变更时重新创建运行目录，不手工篡改哈希检查。

## 6. 输出在哪里

| 路径，相对于 RUN_PATH | 内容 |
|---|---|
| `camera_manifest.json` | 冻结后的场景和照片身份、相机参数 |
| `reference/chunk_*/` | 射线证据、区域及候选缓存 |
| `model/chunk_*/` | 选图、拒绝与重试记录，分块照片纹理导出 |
| `model/finalization.json` | 各块完成状态及有效导出路径 |
| `model/scene_photo_native.glb` | 最终完整模型，贴图内嵌 |
| `model/scene_photo_native.report.json` | 合并与文件完整性记录 |
| `comparison/` | 输入照片、原始模型和新结果的对照 PNG |
| `metrics/` | 输入回放 PSNR、SSIM、LPIPS 等指标 |

目录内可能存在被后续严格检查拒绝的中间尝试，不要随便选择编号较大的中间 GLB；以 `finalization.json` 和最终模型为准。

## 7. Blender 查看

```bash
# 先关闭旧预览窗口，避免同时加载两个大型模型。
BLENDER_BIN=/你的安装路径/blender \
  bash 18_Blender一键打开大厅纹理.sh --texture "$RUN_PATH/model/scene_photo_native.glb"

# 原始模型纯色诊断，也可传任意模型路径。
BLENDER_BIN=/你的安装路径/blender \
  bash 18_Blender一键打开大厅纹理.sh --solid "$GENRECON_SCENE_DIR/scene.glb"
```

18 脚本默认 Blender 是本机 `/home/b/Software/blender-5.0.1-linux-x64/blender`；换机器务必设置 `BLENDER_BIN`。不传路径时仍打开历史大厅结果，不会自动跟随 17 脚本的 `RUN_PATH`。默认纯色，`--texture` 才显示照片贴图。

两种模式都关闭物体黑色轮廓，避免材质分区被描为假裂缝。等待终端 `READY`，首次 GPU 上传仍可能较慢。该设置只改变显示，不改变 GLB 几何或纹理。大模型导入不能保证界面完全不卡。

## 8. 当前验证与限制

- 大厅全部 10 个 chunk、52 个输入视角完成，最终模型约 890.65 MiB。
- 全图 PSNR：12.1950 → 16.8787；SSIM：0.7288 → 0.7744；LPIPS：0.4089 → 0.3220。
- 这些照片也用于重建及纹理制作，以上只是输入回放诊断，不是独立留出视角成绩或论文官方指标。
- 原始与新模型 17,126,410 个三角面位置逐面精确一致；面分区每个原始面恰好保留一次。法线字段不保证逐值一致。
- 用户已反馈关闭描边后视觉效果良好；这不意味着所有曝光差异、来源切换和错误对应都已解决。
- 当前方法无需重新训练纹理解码器；仓库保留的网络适配器训练工具属于另一条实验分支，不能作为本次大厅效果的来源解释。

## 9. 检查代码

轻量预览回归测试：

```bash
"$GENRECON_PYTHON" -m unittest nb_code.tests.test_blender_preview
```

纹理/渲染相关测试在 `nb_code/tests/`。部分测试需要 CUDA/nvdiffrast、Embree、Open3D 等；CUDA 条件跳过不代表实际 GPU 流程通过。不要把某个子集通过描述为整个仓库的所有历史实验均已验证。

## 10. 上传范围与来源

仓库只发布源代码、配置、许可证和说明，不上传大厅照片、点云、GLB、权重、实验缓存、虚拟环境、下载令牌或受许可约束的数据集。文档里指向 `output/` 或 `results/` 的图片链接对应本地产物，克隆后需自行生成。

本版本是原工作区的独立源代码快照，不携带原仓库历史。保留上游 MIT 许可及子模块指针；本地工作区的上游远端和 worktree 不因发布而改变。
