# GenRecon 严格官方对比：核查结果与执行要求

核查日期：2026-11-11。当前要求是按 GenRecon 原论文第 4.1 节的官方流程比较，不再用自行定义的 RGB 诊断替代。

## 先明确现状

**官方模型已运行；严格官方评测尚未完成。** 上一轮 ScanNet++ 的原版推理使用未修改的官方代码及现有发布权重，但评分是独立实现，不是作者的评测程序。此前结果保留为诊断，不进入“官方同协议”列。

## 我们已经完成的实验结果

不是没有运行我们的算法：已完成 ScanNet++ 场景 `09c1414f1b` 的原版与冻结纹理版对照，处理全部 16 个 chunk，并评测全部 27 个官方测试视角。下面是实际测得的数字，不是论文数值或估计值。

| 本地 RGB 评测指标 | GenRecon 原版 | 我们的冻结纹理版 | 我们相对原版 |
|---|---:|---:|---:|
| GT 有效域 PSNR / dB ↑ | 8.578619 | 8.620205 | +0.041586 |
| GT 有效窗口 SSIM ↑ | 0.464609 | 0.463629 | -0.000980，退化 |
| GT 掩码 RGB LPIPS ↓ | 0.691922 | 0.690346 | -0.001576，降低约 0.23% |

**结论：有小幅像素/感知收益，但 SSIM 退化，并出现墙面拼接，尚未证明稳定的整体改善或文字保真改善。**

实际替换了 27,470 个三角面，约占共同预览几何的 0.58%，分布于 `chunk_012`、`chunk_013`、`chunk_015`。两版使用相同的 4,732,720 面预览几何，全部 27 个测试视角的可见性 mask 完全相同。PSNR 在 15/27 视角改善，SSIM 在 13/27 视角退化，RGB LPIPS 在 12/27 视角改善、3/27 退化，其余视角不变。

必须区分两件事：**“我们的版本已有本地实测结果”是真的；“我们的版本已有作者官方同协议成绩”目前仍不成立。** 这里采用无光照 RGB 渲染与照片比较，不等于原论文深度/法线评测，也不能用来证明材质重打光准确性。

- [原版与我们的版本：完整指标 JSON](../results/scannetpp_09c1414f1b/rgb_ab_v1/metrics.json)
- [完整实验报告、原版几何指标与复跑脚本](scannetpp_09c1414f1b_evaluation.md)
- [墙面拼接失败例：参考照片 / 原版 / 我们的版本](../output/scannetpp_09c1414f1b_texture_inputs_v1/method_v1/comparison_rgb_v1/DSC06804_reference_original_method.png)
- [论文公布的各方法结果表](genrecon_paper_comparison_tables.md)

## 官方评测资产核查

本次重新检查的官方公开位置中，没有找到完整评测包：

| 官方位置 | 本次核查结果 |
|---|---|
| [主分支](https://github.com/kasothaphie/GenRecon) | HEAD 仍为 `eaf1468118d20469d17079a4a19737297d2ef87b`；完整递归文件树中未找到评测/测试清单文件 |
| [分支列表](https://api.github.com/repos/kasothaphie/GenRecon/branches) | 仅 main 和 website |
| [Release 列表](https://api.github.com/repos/kasothaphie/GenRecon/releases) | 无 Release 资产 |
| [项目网页](https://kasothaphie.github.io/GenRecon/) | 检查的论文、代码及下载相关链接中未发现完整评测包入口 |
| [权重说明](https://kaldir.vc.cit.tum.de/genrecon/README.md) | 可访问，未发现评测/基准/测试划分说明 |
| [请求完整评测流程的 issue #8](https://github.com/kasothaphie/GenRecon/issues/8) | 仍为 open，0 条回复；本次通过 GitHub API 复核 |

这是对上述公开位置的核查，不排除作者另有未公开或尚未链接的材料。没有替用户发布 issue、发送邮件或提交数据。

## 官方论文测什么

以下来自[论文第 4 节与附录 B](https://arxiv.org/html/2605.23888v1)，不是 RGB 新视角合成协议：

| 评测项 | 官方论文描述 |
|---|---|
| 场景与输入 | ScanNet++、3D-FRONT 各 25 场景，每场景 8 张输入图 |
| 深度 | MAE、RMSE、AbsRel、SqRel |
| 法线 | 角误差 |
| 感知/语义 | 深度图及法线图的 LPIPS、CLIP；不是照片 RGB LPIPS |
| 覆盖 | 完整率，单独反映缺失预测 |
| 3D | Chamfer、F-score@10cm、Normal consistency |
| ScanNet++ 渲染尺寸 | 876x584 |
| 像素误差 | GT 与预测共同有效像素上，跨全部测试帧汇总 |
| 图像级指标 | 使用 GT 有效掩码，逐视角计算后平均 |
| 3D 观察包络 | 完整扫描融合体按 1.1 cm 体素化，向外扩张 15 cm，再限制预测网格评测范围 |
| 3D 采样 | GT 与预测网格各均匀采样 200k 点 |

原文对 F-score 的文字定义为 precision 与 recall 的均值，不能在没有作者实现核对时直接默认采用常见的调和平均 F1。深度/法线图的保存编码、CLIP 具体版本等也需要作者配置确认。

## 已有数据能做什么，还缺什么

**已解决：** 已获授权的 ScanNet++ 数据、一个完整验证场景、相机/COLMAP、扫描网格，以及未修改官方模型的成功推理。无需再次申请令牌，也不应把令牌发给作者或放进报告。

**严格官方对比仍缺：**

1. 论文使用的 25 个 ScanNet++ 场景 ID，及对应 8 张输入与全部测试图清单。ScanNet++ 自带训练/测试图划分不能自动视为 GenRecon 论文的划分。
2. 作者实际用于表 1/2 的渲染、有效掩码、深度/法线图编码及指标配置。
3. 作者的 3D 观察包络或生成脚本、扫描融合输入及裁剪/采样实现。当前只下载了该场景的简化扫描网格，没有完整激光点云，不能冒充完整扫描融合包络。
4. 评测所用的预测网格导出/补洞/简化设置，以及匹配的参考输出或逐场景分数。

仓库中虽有 MeshRenderer/PBR renderer 组件，但未发现它们与上述 25 场景、视角、掩码和统计连接成完整的官方评测入口。调用一个官方组件，不等于复现整个官方协议。ScanNet++ 数据集自身的 NVS/语义评测，也不能直接替代 GenRecon 的论文评测。

## 收到官方资产后的固定执行顺序

1. 固定作者版本、数据发布版本、25 场景及视角清单，记录哈希；按该清单补下载所需场景与完整扫描输入，而不是先下载全量。
2. 使用作者入口和配置重跑原版，先核对至少一个匹配的参考输出/逐场景分数，再汇总原版结果。不以“找一例接近论文均值”代替复现验收。
3. 同一输入、点先验、预测几何版本、渲染、mask 和统计方式下运行改进版；保留全部成功和失败场景。
4. 用官方脚本生成主表，新增指标另表说明，不把 RGB PSNR/LPIPS 填进深度或法线列。

**在这些资产没有拿到之前，不继续运行另一套近似指标并称其为官方结果。** 若后续选择按论文文字独立重实现，必须单独标注并获得用户认可，不能与当前“严格官方”要求混同。

## 纯纹理方法在官方表中应如何解释

当前冻结方法保留共同预览几何。相同几何、相机和渲染配置下，深度、法线和几何完整率原则上不因材质改变而改善，官方几何表应主要作为“不损坏几何”的检查，不能用来证明文字更清楚。

若改进版经过简化，而原版使用原始网格，不能把两者几何差异归因于纹理算法。必须使用相同导出设置，并把简化影响另列。

文字收益需要另外的 RGB/文字保真协议，并明确标为新增实验；即使使用官方 PBR 渲染器，也不能在未匹配照明时，把重打光后的 RGB 分数称为论文已有的官方指标。

## 可直接向作者索取的最小清单

- Evaluation scene IDs and input/held-out image lists for Tables 1–4.
- Evaluation entrypoint, environment and configuration.
- Depth/normal rendering, image encoding, masks, LPIPS and CLIP settings.
- ScanNet++ observation-envelope construction assets/code and mesh export settings.
- One reference reconstruction and its per-scene scores for validation.

现有[ScanNet++ 诊断报告](scannetpp_09c1414f1b_evaluation.md)和[论文式对比表](genrecon_paper_comparison_tables.md)均继续保留原始记录；官方同协议结果仍为待测。
