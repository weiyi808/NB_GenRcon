# STRinGS-360 books 完整场景进度

更新时间：2026-11-04。

## 当前结论

原始 GenRecon 已在本地 A5000 完成两轮完整场景重建，均为 11 个 chunk：32 个裁剪视角的冒烟版，以及全部 117 张训练照片、234 个裁剪视角的完整输入版。完整纹理后处理、全场景合并和三个固定测试视角 PNG 也已跑通。

**流程跑通，但方法效果未通过：部分文字变清楚，同时仍有严重错贴、拉伸和碎片。不能作为成功实验，也不进入网络训练。**

原始结果目录分别是 `output/strings360_books_genrecon_smoke`、`output/strings360_books_genrecon_all117`。各目录的 `glb_preview/scene.glb` 为独立轻量全场景导出，`heldout_preview/` 保存固定测试相机 `00001/00065/00129` 的参考图、渲染图和对比图。左为参考，右为原始 GenRecon。

预览采用 2048 纹理、每块简化目标 100000、跳过额外重网格化。默认高密度 UV 展开耗时过长，已停止；未简化 `mesh.ply` 和烘焙输入仍保留。全部训练照片版原始网格有 4,586,007 顶点、9,457,600 面。不能将轻量预览等同于默认高精度导出或正式论文指标。

## 已完成

- 原始目录：`/data/genrecon_research/datasets/strings360/books`。
- 原始数据：134 张已注册图像，88,717 个稀疏点；PINHOLE 相机，图像尺寸 1507 x 1001。
- 按文件名排序，零起始索引每 8 张取 1 张作为测试：117 张训练图、17 张测试图。
- 初始未对齐输入在 `testdata/strings360_books_train`；实际重建使用 `testdata/strings360_books_train_zup`，兼容现有 `Iphone` 输入模式。
- `rgb/` 只包含训练照片的软链接；`colmap/` 只导出训练相机和训练轨迹。
- 保留至少两个有效训练视角支持的 85,373 个点，点颜色由训练图观测重算，不使用测试图 RGB。
- 剔除 15 条落在图像范围外的训练特征观测，不将它们钳制到边缘取色。
- `split_manifest.json` 保存训练/测试名单、测试相机、源标定文件哈希及协议限制。

回读导出 COLMAP 后，117 个训练相机的位姿和全部导出点坐标均与原始模型一致，训练轨迹中没有测试视角。适配器的 6 项单元测试通过，包括测试照片不可解码时仍能准备训练输入的检查。

## 必须保留的限制

这里仍使用官方全视角 SfM 几何和相机位姿，只过滤训练轨迹并重算颜色，**不是训练图独立运行 COLMAP 的结果**。论文需披露此协议，并让对比方法使用一致的 SfM 初始化。若要研究严格训练图独立重建，须另建实验。

训练相机平均向上方向与原始 Z 轴相差约 106.5 度。实际重建使用新增的 `--align-camera-up` 对齐，并同步转换点云和全部训练/测试相机，保存变换矩阵；尺度仍为任意 SfM 尺度。相机向上估计不是重力真值。原始未对齐版本仍保留。相机投影测试包含非单位缩放和平移。

## 运行环境

- 本地旧 conda 环境仍报 I/O 错误，没有修改它。
- 已在工作区建立 `.venv_strings`：Python 3.12、PyTorch 2.7.1+cu126、CUDA 12.6、xformers；CuMesh、FlexGEMM、o_voxel、nvdiffrast 已编译并实际运行。冻结依赖在 `results/strings360_books/runtime_freeze.txt`。
- 远端独立目录 `/home/ps/codespace_bnb/genrecon_strings_benchmark` 保留基础依赖与 FlexGEMM。因传输慢，两个大权重同步进程已停止，原纹理项目环境未改动，也未复制账号凭据。
- 本次实际结果均在本地 A5000 计算。全部照片版解码阶段峰值约 6.38 GB，但这不是整个流程峰值；全部图像编码/条件聚合的显存需求更高。

## 复现已完成步骤

适配器：`nb_code/prepare_strings_scene.py`。依赖 `pycolmap`、NumPy 和 Pillow。

```bash
# 本次验证使用的本地解释器与临时依赖位置。
env PYTHONPATH=/tmp/genrecon-modern-deps:. python3 -m unittest \
  nb_code.tests.test_prepare_strings_scene

# 输出目录必须不存在，不覆盖已有结果。
env PYTHONPATH=/tmp/genrecon-modern-deps:. python3 -m nb_code.prepare_strings_scene \
  --source /data/genrecon_research/datasets/strings360/books \
  --output testdata/strings360_books_train_zup --align-camera-up
```

输入目录已经生成，不需要再次执行准备命令；重新准备时应使用新的输出目录。临时依赖目录在系统清理后可能失效。

## 后续顺序

1. 全流程已跑通；下一步先定位错误平面投影与几何支持不足，不能只调 padding、超分或直接开始训练。
2. 接入相同几何的 Best View 与传统纹理强基线，不能只与模糊原纹理比较。
3. 正式评价需覆盖全部 17 个留出视角，接入官方掩码/OCR，并补独立文字参考与错误表面标注。
4. STRinGS/3DGS 同协议复现及未参与设计的新场景尚未完成。books 已参与设计，始终属于 development。

## 新发现的相机接口问题

原始导出的 `cameras.json` 中，内参已对应左右裁剪图，但路径仍指向完整原图。GenRecon 内部处理了裁剪，但这份元数据不能直接用于后处理投影。

训练图 `00002.jpg` 的稀疏点重投影：直接使用这份元数据，中位误差 395.87 px、P90 620.31 px；使用完整原图和训练 COLMAP 原图内参后，中位误差 0.287 px、P90 1.006 px。

修正后的纹理输入在 `output/strings360_books_texture_inputs_v2`，由 `nb_code/prepare_strings_texture_inputs.py` 生成，保持基线 GLB 不变，只重新配对 117 张原图、原图内参和正确的 chunk-0 外参。按图像哈希重映射已生成的输入检测，不使用测试文字 GT。旧 `output/strings360_books_texture_pilot` 仅保留作接口审计，不要用于纹理实验。

这是工程接口修复，不是论文创新点。本次确认 books 受影响；旧自采结果是否受影响仍需另行审计，不能一概断言。

## 新运行入口

```bash
bash 12_STRinGS完整场景重建.sh --help
bash 12_STRinGS完整场景重建.sh check

# 不覆盖已有结果，使用新目录。
NUM_IMGS_PER_SCENE=999 OUTPUT_PATH=output/books_new_run \
  bash 12_STRinGS完整场景重建.sh run
OUTPUT_PATH=output/books_new_run \
  bash 12_STRinGS完整场景重建.sh preview-glb
```

`NUM_IMGS_PER_SCENE` 是裁剪条件视角数，不是原始照片数。默认 32 为冒烟，999 可容纳本场景全部 234 个裁剪视角。`glb` 为默认较慢导出，`preview-glb` 为独立轻量预览。当前推理是单 GPU，不自动使用双卡。

## 测试与方法状态

`protocol.json` 显式绑定场景身份、网格、标定、点先验及训练/留出图身份，仍只属于 development，声明来源不等于独立构建证明，不允许自动进入网络训练。

完整 11 个 chunk 的证据、细化、跨块协调、支持补全及照片材质导出已完成，缓存位于 `output/strings360_books_texture_inputs_v2/method_v1`。

方法全场景 GLB：`output/strings360_books_texture_inputs_v2/method_v1/scene_photo_native.glb`。合并保留 1,047,972 个三角面、303 个材质子网格，验证几何、法线、材质像素、基础 UV 和辅助 UV。未改变原始几何，不是叠加第二层网格。

三栏对比在该目录 `comparison/`，从左到右为留出参考、原始 GenRecon、改进纹理：

- `00001_reference_original_method.png`：原始模型的大平面遮挡书本；方法还把书本内容投到了错误平面，明确失败。
- `00065_reference_original_method.png`：部分书脊文字更清楚，但有重复、断裂和错误覆盖，不能只截清楚部分声称成功。
- `00129_reference_original_method.png`：顶部封面有明显拉伸、模糊和碎片，未恢复可靠文字。

三个视角的参考图像逐像素相同，原始与改进结果的可见性 mask 也完全一致，差异像素数均为 0。问题不是靠删除遮挡几何或改动相机获得的结果差别。

这轮说明：基于当前网格的精确射线可见性，并不等于正确物理表面对应。源照片可以在错误的前景平面上通过“可见性”检查。后续需要独立的输入点云表面支持/深度一致性及跨视角对应风险，而不能仅以锐度收益和网格自身遮挡作为可靠性证明。这个判断仍是开发诊断，不是已完成的科学结论。

`protocol_bound_v2.json` 进一步绑定每个相机编号对应的图像哈希。已有数值证据经 `protocol_bound_v2.evidence_audit.json` 对全部 11 块复核，未修改旧缓存；这只审计输入关联，不冒充独立先验构建证明。未来重新收集应使用新协议和新的方法输出目录，避免混用冻结缓存。

期间兼容了 Trimesh 5 不再保留根节点自身父节点记录的变化，仍严格验证子节点、变换、UV 和材质。14 项导出测试在本地 Trimesh 5.2.0 与远端 4.6.8 均通过，合并模块 4 项测试通过。

日志在 `results/strings360_books/logs/`。较广回归 `test_atlas_baker` 共 108 项，103 通过、4 跳过、1 失败。失败在未于本轮修改的 `project_texture.py`：旧 mock 期待一次区域构建，当前工作区实际调用两次。没有将整套测试宣称为通过，也没有回退已有代码。当前没有可用于论文表格的正式性能结论。当前计算已结束，没有训练任务或推理任务留在后台。

### 最终交付校验

针对准备数据、启动脚本、CUDA 全场景渲染、协议绑定、照片材质合并、对比图和 GLB 导出的 54 项测试全部通过，日志为 `results/strings360_books/logs/final_verification.log`。这不替代上面已披露的较广回归失败。

合并器额外修复了各纹理槽 UV 选择与采样器元数据保留、并发发布禁止覆盖；对比器拒绝尺寸不一致的 mask。已有交付 GLB 未改写，另以新校验逻辑复核全部 303 个材质子网格：纹理绑定差异为 0，各源文件哈希及合并报告哈希一致，审计日志为 `results/strings360_books/logs/merge_routing_audit.log`。因此当前看到的错贴不能归因于这次合并丢失 UV 路由。

## 首轮定量结果：17 个留出视角

现已补齐标准图像指标，结果在 [指标报告](../results/strings360_books/image_metrics_eval17/README.md)，逐视角数值、输入哈希与依赖版本在同目录 `metrics.json`。

| 方法 | 全图 PSNR ↑ | 全图 SSIM ↑ | 全图 LPIPS ↓ | 共同可见 PSNR ↑ | 共同可见 SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| 原始 GenRecon | 9.842757 | 0.380327 | 0.707499 | 11.131807 | 0.386822 |
| 当前纹理方法 | 10.119301 | 0.394704 | 0.617241 | 11.644999 | 0.406703 |

协议：全部 17 个留出视角，1024x680，无光照渲染、相同灰色背景，相同轻量预览几何。按视角计算后取算术均值，sRGB PNG /255，无测试图颜色或曝光拟合。SSIM 使用 Gaussian sigma=1.5、11x11、总体协方差，LPIPS 使用预训练 AlexNet、学习权重 v0.1，输入按官方实现从 [0,1] 归一化。

原始和改进的 17 个几何可见性 mask 均相同，共同可见像素比例均值为 83.04%。共同可见 SSIM 只取窗口完整位于 mask 内的值，其有效像素比例均值为 79.33%。mask 来自模型，不是真实前景标注；不将掩码后的特征均值当作标准 LPIPS，LPIPS 只报告全图。

全图 PSNR 平均提升 0.277 dB、SSIM 提升 0.0144、LPIPS 降低约 12.76%。PSNR 在 13/17 视角改善，SSIM 在 9/17 视角改善，LPIPS 在 17/17 视角改善。**感知相似度改善，但像素和结构收益不均匀，绝对质量仍低，不能据此宣布错贴或文字恢复成功。**

这不是官方 STRinGS 评测协议，也不是独立泛化结果。输入 SfM 仍有先前披露的全视图来源；books 仍是开发场景。文字 CER、覆盖/完整率和错误表面率、强基线与新场景仍未补齐。上述新结果取代前文“尚未计算图像指标”的旧进度，但不改变视觉失败诊断。

新增指标与渲染回归共 11 项通过，包含 CUDA 渲染测试；见 `results/strings360_books/logs/test_image_metric_regression_cuda.log`。

### 指标复现

已有两版渲染分别保存在 `output/strings360_books_genrecon_all117/heldout_eval17` 和 `output/strings360_books_texture_inputs_v2/method_v1/heldout_eval17`，无需再次运行重建。用新目录避免覆盖本次结果：

```bash
env HOME="$PWD/.cache/strings-runtime" \
  .venv_strings/bin/python -m nb_code.evaluate_strings_metrics \
  --baseline output/strings360_books_genrecon_all117/heldout_eval17_hashed \
  --method output/strings360_books_texture_inputs_v2/method_v1/heldout_eval17_hashed \
  --manifest testdata/strings360_books_train_zup/split_manifest.json \
  --baseline-glb output/strings360_books_genrecon_all117/glb_preview/scene.glb \
  --method-glb output/strings360_books_texture_inputs_v2/method_v1/scene_photo_native.glb \
  --output results/strings360_books/image_metrics_eval17_repeat
```

## 后续迭代：训练轨迹安全约束

已完成 117 个训练相机的 SfM 轨迹审计、全场景整面约束、11 块导出合并及同协议 17 视角评测。详细结果与复现命令见 [轨迹约束消融报告](texture_track_guard_status.md)。

新消融 PSNR 10.105464、SSIM 0.395602、LPIPS 0.624351；与上一版相比仅 SSIM 微升，PSNR 和 LPIPS 略退，同时撤回约 29.75% 原有投影面积。因此不升级为推荐结果，`method_v1` 继续保留。某些错误平面的照片投影被抑制，但假几何仍在，说明回退约束不能替代几何对应修复。正式文字与错误表面标注仍缺失，未开始网络训练。

## 11 月 5 日：伪表面几何清理

原始 PLY 与导出 GLB 的训练轨迹深度诊断表明，主要错误已存在于原始合并几何。新增索引级自由空间剔除，在 17 视角上得到 PSNR 10.294380、SSIM 0.380825、LPIPS 0.565011；PSNR/LPIPS 提升，但相对上一版 SSIM 下降、模型可见覆盖损失 3.88 个百分点。该版仅作候选，不自动覆盖旧版；[详细报告与完整 GLB](texture_free_space_geometry_status.md)。

评测器现在要求 PNG 哈希和可见像素计数绑定。已新增三版 `heldout_eval17_hashed` 缓存，153 张输入/渲染/mask PNG 与旧缓存完全一致；旧报告未改写。上面的指标复现命令已更新到新缓存。新评测会明确报告几何可见性变化，不再假定几何相同；完美匹配的无穷 PSNR 也可以正常发布。44 项定向测试通过，无网络训练。
