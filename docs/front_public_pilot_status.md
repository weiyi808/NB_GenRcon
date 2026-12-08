# 公开 3D-FRONT 样例：官方原版流程验证

## 目前做到哪一步

**已找到并跑通一个有可核对 GT 的公开合成候选，原版基础几何表现正常；但尚未完成 GenRecon 原论文测试指标复现。**

这次不是继续在 books 的失败基线上调参数。使用独立、未修改的官方源码生成了完整原始网格，并对预先固定的三个留出视角做了深度诊断。没有接入我们的纹理修复、网络适配器或几何剔除，也没有自动开始“改进版优于原版”的实验。

## 数据与来源

- 来源：[huanngzh/3D-Front 的 MIDI 重发布](https://huggingface.co/datasets/huanngzh/3D-Front)，许可 CC-BY-NC-4.0，固定版本 `156fc5312ea613d4e92cbf5da1fddfa61bbad3b2`。
- 房间：`fe6717d3-31e0-41a2-83e6-98c29c3461df/SecondBedroom-1656`。
- 选择理由：几何测试压缩包中遇到的第一个房间，在任何模型效果和分数产生前固定，不按改善结果挑场景。
- 已验证属于 MIDI 发布的 1,000 房间测试划分；**未验证属于 GenRecon 的 25 个测试场景，也不能排除与其训练资产重叠**。
- 数据目录：`/data/genrecon_research/datasets/3dfront_midi_pilot`。提取约 10.93 MB，只读取约 37.46 MB 压缩前缀，没有下载整套 TB 级数据。未验证完整压缩包的全文件 checksum；固定版本、提取文件哈希与清单均保留。

## 先修正了数据对应，而不是盲目跑模型

相机元数据有两种不同编号：`locations.index` 与 `frames` 中的文件名并不一致，部分内嵌文件名在发布包中不存在。GT 深度不能误当作欧氏射线距离。

用 GT 网格独立检查全部 11 个视角：

| 对应假设 | 匹配视角 | 平均 mask IoU | 平均逐视角深度绝对误差中位数 |
|---|---:|---:|---:|
| 家具清单 + index + 相机 Z 深度 | 11 | 0.999974 | 0.000940 |
| 家具清单 + 内嵌文件名 + 相机 Z 深度 | 7 | 0.551413 | 0.150596 |
| 加入额外 ceil.glb + index + 相机 Z 深度 | 11 | 0.531625 | 0.022901 |

因此冻结使用 `index` 与相机 Z 深度。四个清单家具构成与发布深度匹配的 GT；额外 `ceil.glb` 仍原样保留，但不作为已验证 GT。`rerender_*.webp` 与原始几何渲染不同，输入使用原始 `render_*.webp`，不拿重绘图冒充几何 GT。

审计：[机器报告](../results/genrecon_reproduction/front_pilot_audit/report.json)。误差单位是发布包的归一化坐标单位，不是米。该表只验证数据对应，不是模型指标。

## 原版推理设置与结果

- 官方代码目录：`baselines/genrecon_official`，提交 `eaf1468118d20469d17079a4a19737297d2ef87b`，运行后仍是干净工作树。
- 复用隔离环境的 PyTorch 2.7.1、torchvision 0.22.1、xformers 0.0.31 与 CUDA 12.6；没有宣称完全复刻作者运行环境。三个模型文件的 SHA-256 已记录在 `results/genrecon_reproduction/checkpoint_fingerprints.log`，这是本轮推理后的本地身份记录，不是作者远端 checksum 认证。
- 输入：固定索引 0–7，共 8 张 RGB；索引 8–10 为留出，未加入条件池。
- 点先验：仅从上述 8 张输入视图的深度反投影采样 10,000 点，不使用留出深度；官方默认过滤后保留 9,589 点。不伪造 SfM 观测轨迹。
- 原版实际记录 8 个条件视图、4 个 chunk；512 流程、seed 42、原版配置、每阶段 12 步、chunk factor 1.11、最小重叠 1/4。
- 本地 A5000 完成推理。形状/纹理解码日志峰值分别为 5.94/6.43 GB，**不是整个推理过程的全局显存峰值**。
- 初次调用的可选 `skip_point_cleaning` 与官方 `IphoneChunker` 构造器不兼容；没有修改官方源码，只删除该参数，按原生默认过滤，在独立 v2 目录重跑成功。
- 原始输出：[mesh.ply](../output/front_midi_pilot_official_v2/mesh.ply)，5,491,118 顶点、11,369,178 面。未做 GLB 简化或任何我们的方法后处理。

## 三个留出视角的深度诊断

沿原始 768 分辨率的像素中心以固定 stride=4 采样；误差在共同有效像素上跨帧汇总，缺失预测单独计入完整性。

| 视角 | MAE（发布单位）↓ | RMSE（发布单位）↓ | AbsRel ↓ | 完整性 ↑ |
|---|---:|---:|---:|---:|
| 0008 | 0.016713 | 0.048247 | 0.006409 | 98.46% |
| 0009 | 0.192050 | 0.412248 | 0.056249 | 96.39% |
| 0010 | 0.037071 | 0.124942 | 0.013057 | 95.02% |
| 跨帧像素汇总 | **0.072526** | **0.231413** | **0.022571** | **96.67%** |

GT 有效采样点 39,747，共同有效 38,425。背景/未定义区域不算 GT。这是以家具为主的简单候选，不是完整建筑室内场景，不能因数值低于论文多场景均值就宣称复现或超越论文。

- [0008 深度对比](../results/genrecon_reproduction/front_pilot_depth_verified/depth_0008_comparison.png)：左 GT，右原版；仅展示时共用灰度范围，指标使用未归一化的深度值。
- [0009 深度对比](../results/genrecon_reproduction/front_pilot_depth_verified/depth_0009_comparison.png)：保留较差视角，不只展示最好的一张。
- [逐视角报告](../results/genrecon_reproduction/front_pilot_depth_verified/report.json)：含输入、GT 深度、网格和代码哈希。

## 能证明什么，不能证明什么

能证明：同一份干净官方代码和现有权重，在正确配对的公开合成数据上可以生成较合理的几何。此前 books 的失败不能简单等同于 GenRecon 在所有数据上均失效；已有基础可以做后续受控流程测试。

该房间也尚未确认有适合作文字保真评测的标注，因此主要作为原版几何流程的健康检查，不能直接替代文字提升的核心实验场景。

不能证明：原论文的官方测试集、官方逐场景参考、米制尺度、512 评测渲染、GT mask/观测包络和完整指标已经复现。也没有完成官方 RGB/PBR 渲染、文字保真或我们方法的公平 A/B。GT 渲染照明与预测材质不同，不能直接用任意无光照渲染去凑 RGB PSNR。

正式论文复现仍需授权数据及作者的具体划分/评测资产；这个候选是流程验证，不替代该门槛。下一步可先冻结它验证 A/B 实现，但任何论文比较必须明确是新建协议，而非作者官方数值复现。

## 使用入口

[13_GenRecon公开合成样例原版验证.sh](../13_GenRecon公开合成样例原版验证.sh)：

```bash
bash 13_GenRecon公开合成样例原版验证.sh check
bash 13_GenRecon公开合成样例原版验证.sh preview

# 重新生成必须用新目录；保留现有原版结果。
OUTPUT_PATH="$PWD/output/front_pilot_repeat" \
  bash 13_GenRecon公开合成样例原版验证.sh run

OUTPUT_PATH="$PWD/output/front_pilot_repeat" \
DEPTH_OUTPUT="$PWD/results/genrecon_reproduction/front_depth_repeat" \
  bash 13_GenRecon公开合成样例原版验证.sh depth
```

数据采集/审计/准备代码分别为 `nb_code/fetch_front_pilot.py`、`nb_code/audit_front_pilot.py`、`nb_code/prepare_front_pilot.py`；深度诊断为 `nb_code/evaluate_front_pilot_depth.py`。

## 审查后的约束与复核

补齐了四项原先不够严格的实现约束：压缩包的 PAX 等扩展元数据也必须计入解压字节预算；准备阶段消费的 RGB/深度与原始清单哈希一致；8 张 RGB 和三个 COLMAP 文件均冻结哈希，启动前检查点先验完整性；评测强制恰好三个唯一留出视角 0008/0009/0010，且位姿、内参、分辨率和源路径与原始元数据一致，GT 深度也验证原始清单哈希。

审查确认本次已有原始资产与结果哈希匹配，没有发现本次实际使用留出 GT 的证据；修复针对的是未来误换文件可能绕过检查的问题。16 项定向测试通过，包含上述回归，不代表整个仓库测试全部通过。

审查后默认输入改为 `testdata/front_midi_pilot_input_verified`。与原模型实际使用的 `front_midi_pilot_input` 相比，8 张 PNG 和三个 COLMAP 数据文件逐字节一致，只增加了校验元数据，因此复用了现有原版网格，没有冒充第二次独立重建。以新校验重新评测后，汇总分数与初算完全一致；比对记录在 `results/genrecon_reproduction/input_contract_upgrade.log`。

日志在 `results/genrecon_reproduction/official_pilot_run_v2.log`、`pilot_depth_verified.log` 与 `pilot_tests_verified.log`。原版推理已结束，没有训练任务留在后台。

## 后续：已补冻结纹理方法的 RGB 对照

2026-11-06 另行导出了共同的轻量 GLB，并完成全部四个 chunk 的纹理处理、合并和三个留出视角的 RGB 评分。原版与文字策略版均为 PSNR 17.8464、SSIM 0.2302、RGB LPIPS 0.4142，三个 RGB 输出逐像素相同。原因是输入未检出文字，最终替换面数为零，不能称为提升。

本节更新前文“尚未完成 A/B”的进度，但不改变正式论文复现仍未完成的结论。这是预览几何的 RGB 对照，不是原始网格深度重测；材质与 GT 照明不匹配，绝对 RGB 分数只作诊断。[本轮指标、适用范围与完整结果](current_evaluation_summary_20261106.md)。
