# GenRecon 观测条件纹理细化训练说明

## 1. 当前阶段目标

本阶段冻结 GenRecon 已解码的稀疏纹理结果，在其上训练一个轻量观测融合网络。网络读取配准的多视角原图颜色和可靠性，预测：

- 多视角权重；
- 有界 RGB 修正量；
- 原纹理替换门控；
- 观测置信度。

这一步用于验证“清晰文字能否由相机观测学习性地替换模糊生成纹理”，并避免逐面相机切换造成的颜色破碎。它是冻结解码输出 baseline，不是最终的 GenRecon 内部联合解码结构。

## 2. 数据缓存

生成命令：

```bash
./train_observation_texture_refiner.sh \
  --cache-only \
  --scene-dir /media/b/workspace/projects/vision/GenRecon/output/2F-DT-part01_zup \
  --image-root /media/b/workspace/projects/vision/GenRecon/testdata/2F-DT-part01_zup \
  --part-name chunk_007 \
  --gpu-id 0
```

本地输出：

- `output/2F-DT-part01_zup/observation_texture_cache/chunk_007.pt`
- `output/2F-DT-part01_zup/observation_texture_cache/chunk_007.metadata.json`
- `output/2F-DT-part01_zup/observation_texture_cache/metadata.json`（chunk 元数据索引）

缓存包含稀疏体素坐标、GenRecon 原始 RGB、8 个条件相机的采样 RGB、深度一致性/边界/清晰度可靠性、独立留出相机目标、有效掩码和六邻域边。条件相机与目标相机严格分开，避免直接复制训练目标。每个 chunk 的 `input_digest` 会哈希场景张量、相机配置和实际使用的原图内容；相机图像还必须位于 `--image-root` 内。生成器会在投影结束后重新核对输入摘要，metadata 记录缓存文件自身的 `cache_digest`，生产训练数据集在加载前强制验证二者匹配。

`chunk_007` 实测缓存：

| 项目 | 数值 |
| --- | ---: |
| 缓存大小 | 67 MB |
| 稀疏点数 | 250,000 |
| 邻接边数 | 129,351 |
| 有条件观测点数 | 175,190 |
| 有留出监督点数 | 175,270 |
| 条件相机数 | 8 |
| 留出目标相机数 | 11 |
| 摘要覆盖的原图数 | 19 |

## 3. A5000 Profile

运行命令：

```bash
./train_observation_texture_refiner.sh \
  --train-only \
  --profile \
  --scene-dir /media/b/workspace/projects/vision/GenRecon/output/2F-DT-part01_zup \
  --part-name chunk_007 \
  --gpu-id 0
```

`--profile` 默认完整运行 200 步，其中前 10 步记录 PyTorch profiler trace。摘要位于：

`results/observation_texture_refiner_chunk007/profile_summary.json`

2026-07-22 在 RTX A5000 24 GB 上的实测：

| 项目 | 数值 |
| --- | ---: |
| 可训练参数 | 19,108 |
| 步数 | 200 |
| 总耗时 | 253.31 s |
| 平均步耗时 | 1.267 s |
| 峰值 allocated VRAM | 4,825.84 MB |
| 峰值 reserved VRAM | 5,410 MB |
| 首步总 loss | 0.15905 |
| 末步总 loss | 0.11676 |
| 预计 30k 步耗时 | 10.55 h（含 profiler 的保守估计） |
| loss/参数/梯度有限性 | 全部通过 |

结论：A5000 可稳定承担缓存生成、模型开发和冻结解码 baseline；双 4090D 留给后续解码器内部注入及论文主实验。

## 4. 单样本过拟合验证

运行命令：

```bash
./train_observation_texture_refiner.sh \
  --train-only \
  --max-steps 2000 \
  --scene-dir /media/b/workspace/projects/vision/GenRecon/output/2F-DT-part01_zup \
  --part-name chunk_007 \
  --gpu-id 0 \
  --results-dir results/observation_texture_refiner_chunk007_overfit
```

实测训练约 0.65 小时，2,000 步完整结束并保存 1,000/2,000 步检查点。steady-state 平均约 1.173 秒/步，对应 30k 步约 9.78 小时。

| 验收项 | 实测 | 判定 |
| --- | ---: | --- |
| 前 20 步 RGB loss 中位数 | 0.14755 | 基准 |
| 后 20 步 RGB loss 中位数 | 0.03444 | 通过 |
| RGB loss 降幅 | 76.66% | 通过，要求至少 50% |
| 留出目标支持区域 gate 均值 | 0.98697 | 通过 |
| 留出目标未支持区域 gate 均值 | 0.00291 | 通过 |
| target gate gap | 0.98406 | 通过，要求至少 0.25 |
| 未观测区域最大 RGB 改变量 | 0 | 通过 |
| 日志数值有限性 | 全部有限 | 通过 |

最终数值报告：

`results/observation_texture_refiner_chunk007_overfit/samples/final/report.json`

训练曲线：

`results/observation_texture_refiner_chunk007_overfit/overfit_loss.png`

最终检查点：

`results/observation_texture_refiner_chunk007_overfit/ckpts/refiner_step0002000.pt`

## 5. 查看 PLY 中间结果

用同一个点云查看器、同一视角和同一 point size 对比以下三个文件：

- `samples/final/generated.ply`：冻结的 GenRecon 原始纹理；
- `samples/final/target.ply`：留出相机形成的监督目标；
- `samples/final/final.ply`：训练后的观测条件纹理。

完整目录为：

`results/observation_texture_refiner_chunk007_overfit/samples/final/`

已生成两个无需浏览器的 PNG 总览：

- `results/observation_texture_refiner_chunk007_overfit/final_ply_orthographic_comparison.png`
- `results/observation_texture_refiner_chunk007_overfit/final_ply_text_region_comparison.png`

这些 PLY 使用稀疏体素索引坐标，只用于颜色变化诊断，不等同于最终 GLB。PNG 正交投影可以检查整体变化，但点云孔洞和前后表面遮挡使其不能可靠判断文字笔画。论文视觉验收仍应在点云查看器中重点检查：白色文字是否从半透明边缘变成实体替换、墙面低频颜色是否保持连续、未观测区域是否和 `generated.ply` 一致。

## 6. 常见问题

- `observed_rgb must stay in [0, 1]`：归一化图像的双线性插值发生浮点边界上溢。当前代码已在 RGB 采样入口限制到 `[0,1]`，不要放宽缓存校验。
- `BasicTrainer.run_step() missing ... data_list`：旧 profiler 未加载 batch。当前通用 profiler 已修复，纹理训练器还会写 `profile_summary.json`。
- 脚本失败但返回 0：旧的 `train.py` 自动重试会吞掉最终异常。当前启动脚本固定传入 `--auto_retry 0`，错误会直接返回非零状态。
- CUDA OOM：先降低配置中的 `dataset.args.max_points`，不要降低图像原始分辨率来掩盖显存问题；缓存仍可保留完整 25 万点。
- 有效观测过少：检查 `metadata.json`，再核对相机位姿、`depth_tolerance` 和场景坐标系，不能直接把无深度一致性的颜色作为监督。

## 7. 下一阶段

冻结解码 baseline 的数值门槛已经通过。下一阶段应将观测表示注入 `SparseUnetVaeDecoder` 的 256/128/64 多尺度纹理层，在双 4090D 上依次进行：

1. 冻结主干，仅训练观测适配器；
2. 解冻纹理解码器后半段；
3. 完整纹理解码器联合微调；
4. 与原 GenRecon、单图投影、逐面 Best View、区域一致投影和本 baseline 做统一渲染评价。

进入下一阶段前仍需人工确认 `final.ply` 中的文字实体替换视觉效果。若视觉失败，即使 loss 通过，也应先检查监督目标和颜色融合，而不是直接扩大网络或启动多 GPU 全量训练。

## 8. A5000 观测解码器实验 Wrapper

第 1--7 节记录的是冻结观测纹理 refiner baseline；本节是独立的 decoder-injection 训练工作流，不应把两套 profile、结果目录或显存数据混为一谈。

`03_chunk007_A5000_观测解码器训练.sh` 是 A5000 实验的统一入口。默认行为是复用已经验证过的 `chunk_007` decoder cache，启用 `64` 单 stage，并启动一个全新的 200 步训练；默认不会重新生成 cache。只有 `MODE=cache` 或 `MODE=all` 才会调用现有 launcher 重新执行 cache 的 capture/build 流程。

默认结果目录为：

`$DATA_ROOT/results/observation_texture_decoder_${PART_NAME}_a5000_${STAGE_TAG}`

其中 `STAGE_TAG` 把逗号替换为下划线，例如 `128,64` 对应 `128_64`。默认 cache、配置和输入路径分别为：

- `$DATA_ROOT/output/2F-DT-part01_zup/observation_texture_decoder_cache`
- `configs/scvae/tex_vae_trellis2_capture_quick.json`（`DECODER_CONFIG`）
- `configs/texture_refinement/observation_decoder_injection_a5000.json`
- `$DATA_ROOT/testdata/2F-DT-part01_zup`

### 可编辑参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `MODE` | `train` | `train` 只训练，`cache` 只重建 cache，`all` 先重建 cache 再训练 |
| `STAGES` | `64` | 允许 `64`、`128,64`、`256,128,64` |
| `MAX_STEPS` | `200` | 正整数；resume 时可增加目标步数 |
| `LEARNING_RATE` | `0.0001` | 有限且大于 0 的学习率 |
| `RESUME` | `0` | `0` 创建新实验，`1` 从最新完整 checkpoint 恢复 |
| `GPU_ID` | `0` | 暴露给训练进程的 CUDA 设备编号 |
| `SAMPLE_INTERVAL` | `50` | snapshot/sample 间隔 |
| `SAVE_INTERVAL` | `200` | checkpoint 保存间隔 |
| `PART_NAME` | `chunk_007` | chunk 名称，格式为 `chunk_NNN` |
| `DRY_RUN` | `0` | `1` 只解析参数、验证 manifest 并打印命令，不创建持久结果 |
| `DATA_ROOT` | `/media/b/workspace/projects/vision/GenRecon` | 数据、输出和 checkpoint 的根目录 |
| `DECODER_CONFIG` | `configs/scvae/tex_vae_trellis2_capture_quick.json` | `MODE=cache/all` 传给 capture/build 的固定 decoder 配置；与已验证 decoder contract 匹配 |

`DECODER_CONFIG` 的默认文件已固定并纳入版本控制，其 decoder 参数与已验证 cache 及训练侧 decoder contract 一致；除非明确要重建另一套兼容 cache，否则不要随意替换。其他重要路径可通过环境变量覆盖：`OUTPUT_ROOT`、`CACHE_DIR`、`OBSERVATION_CACHE`、`SCENE_INPUT`、`SCENE_MODE`、`SS_CKPT`、`SHAPE_CKPT`、`TEX_CKPT`、`CONFIG_TEMPLATE`、`BASE_LAUNCHER`、`TRAIN_SCRIPT`、`RESULT_DIR`、`RUNTIME_CONFIG` 和 `PYTHON`。相对路径按仓库根目录解析；普通路径必须是本地路径，不能通过 URI 或符号链接链绕过路径检查。`PYTHON` 的最终可执行文件符号链接会安全解析到真实目标，但其父路径和解析后的祖先路径仍会拒绝符号链接。`RUNTIME_CONFIG` 必须是 `RESULT_DIR` 的直接子文件。

### 常用命令

```bash
# 默认：复用已有 cache，64-only，全新 200 步训练
./03_chunk007_A5000_观测解码器训练.sh

# 从已有完整 checkpoint 恢复，并把目标步数增加到 500
RESUME=1 MAX_STEPS=500 ./03_chunk007_A5000_观测解码器训练.sh

# 只重新生成 cache，不训练
MODE=cache ./03_chunk007_A5000_观测解码器训练.sh

# 重新生成 cache 后训练 200 步
MODE=all MAX_STEPS=200 ./03_chunk007_A5000_观测解码器训练.sh

# 只打印 128,64 实验命令并做 dry-run 验证
DRY_RUN=1 STAGES=128,64 ./03_chunk007_A5000_观测解码器训练.sh
```

### Stage 选择

- `64` 是已经在 RTX A5000 上验证过的默认配置。其本地 decoder profile 证据位于 `$DATA_ROOT/results/observation_texture_decoder_chunk_007_profile64/profile_summary.json`：`peak_allocated_mb=7789.67724609375`、`peak_reserved_mb=8612.0`、`seconds_per_step=28.373785663297166`，即约 `7.8 GB` allocated、`8.6 GB` reserved。
- `128,64` 和 `256,128,64` 在 24 GB A5000 上可能 OOM，只应作为受控 ablation；更多 stage 不保证质量提升。
- 推荐先固定 `64` 完成长跑和视觉检查，再决定是否进行多 stage 对照实验。

上述 `$DATA_ROOT/results/` 是本机的大型、未跟踪输出证据目录，可能不应提交到版本库，在另一台机器或干净 checkout 中可能不存在；它不是第 3 节 frozen-refiner profile 的结果，也不能用第 3 节的显存和耗时数字替代本 decoder profile。

### 输出结构与 PLY

典型的 `64` 结果目录如下：

```text
$DATA_ROOT/results/observation_texture_decoder_chunk_007_a5000_64/
├── runtime_config.json
├── ckpts/
└── samples/
    └── final/
        ├── original.ply
        ├── predicted.ply
        ├── target.ply
        └── report.json
```

`runtime_config.json` 是本次运行实际使用的配置和 immutable launcher fingerprint；`ckpts/` 保存训练 checkpoint；`samples/final/` 保存最终 snapshot、三份 PLY 和指标报告。`original.ply`、`predicted.ply`、`target.ply` 的文件大小相同是预期现象：三者共享坐标、点数和 PLY 类型，只有 `uchar RGB` 颜色字段不同。判断实验是否有效应查看颜色、`report.json` 指标和点云视觉效果，而不是比较文件大小。

### Resume 安全规则

`RESUME=1` 必须存在一套完整 checkpoint，不能只存在部分模型文件；wrapper 会选择最新完整 checkpoint。已有 `runtime_config.json` 中的 immutable fingerprint 必须与当前 cache、decoder checkpoint/config、stage、part 和学习率完全匹配。`MAX_STEPS` 可以增加，但 stage、cache、checkpoint 或 learning rate 不一致都会拒绝恢复。训练中的 runtime 配置采用事务式发布，避免失败时覆盖原配置。

`RESUME=0` 是 fresh run；`RESULT_DIR` 不存在、为空，或只包含一个普通的 `runtime_config.json` 时都允许启动。除此之外的任何条目都会拒绝，包括旧的 log、sample、未知文件/目录和任意可识别或不可识别的 checkpoint artifact。遇到旧结果时，先归档旧目录，或为本次实验选择新的 `RESULT_DIR`；不要依赖 fresh run 覆盖旧目录。

### Lock 与回滚

真实训练期间会同时持有共享的 `<CACHE_DIR>.launcher.lock` 和本次结果专用的 `<RESULT_DIR>.launcher.lock`，目录中的 `owner` 记录进程信息。`MODE=cache/all` 的真实 capture/build 也使用同一个 cache lock，因此 cache 构建器与读取该 cache 的训练不能并发修改/使用这套数据；不同结果目录也不能绕过该共享保护。dry-run 不获取这两个 lock。

若发生 `SIGKILL` 或断电，先确认没有 cache 构建或训练进程仍在运行，再手动删除确认已经失效的 stale lock 目录；绝不能删除仍被活动进程使用的 cache lock 或 result lock。正常退出、失败退出和可处理的中断会由 wrapper 自动释放其持有的 lock。

runtime 配置发布前会保留临时 backup；训练失败时 wrapper 会尝试恢复原配置并清理临时文件。若 stderr 报告 rollback 失败，保留下来的 `.runtime_config.backup.*` 是诊断和人工恢复入口：确认进程已停止后，将该 backup 手动恢复到 `runtime_config.json`，并根据错误信息处理残留候选文件。不要把删除 lock 当作恢复配置的替代操作。

### Dry-run 与 preflight

通常的 `DRY_RUN=1`（`RESUME=0`）在 cache 已存在时只做 manifest-only 验证、生成临时 runtime 配置并打印命令；manifest-only 不会加载 cache 的 `.pt` tensor payload，也不创建结果目录或 launcher lock。但 runtime 生成会对 metadata 中的外部 decoder checkpoint/config 做 SHA-256 校验，可能读取约 `1 GB` 的 checkpoint/config 文件并产生明显磁盘耗时。因此真实路径上的普通 train dry-run 仍可能比无 cache 时慢；这不是训练。

`DRY_RUN=1 RESUME=1` 还有一项只读例外：它会定位最新的完整 checkpoint 集，并用 CPU 反序列化其中每个必需 checkpoint 来验证完整性和读取期间未被替换。该过程不修改 checkpoint、不创建持久 runtime/result，也不获取 launcher lock，但可能消耗明显 RAM 和时间。

真实训练会执行完整的 selected-item preflight，实际加载所选 `PART_NAME` 的数据项后才进入训练。`MODE=cache DRY_RUN=1` 只打印 capture/build 命令；`MODE=all DRY_RUN=1` 按 cache 后 train 的顺序打印命令。所有 dry-run 都不应留下 result、runtime 或 lock artifact。

### 推荐 A5000 流程

1. 先执行 `DRY_RUN=1 STAGES=64`，确认路径、stage、checkpoint 模式和命令。
2. 用 `64` 做一次短训练，检查 `samples/final/predicted.ply`、`report.json` 和 loss/显存情况。
3. 确认颜色替换有效后，再把 `MAX_STEPS` 增加到目标训练长度并用 `RESUME=1` 延长同一实验。
4. 只有在 baseline 记录完整后，才用 `128,64` 或 `256,128,64` 做受控 ablation，并单独记录 OOM、耗时、显存和质量结果。
