# 训练点轨迹约束：本轮优化与消融

## 结论

**已实现新的对应风险检查，但本轮不能替换上一版作为整体更好的结果。**

新约束减少了部分错误前景平面上的文字投影，同时也撤回了一些真实书脊上的清晰文字。固定 17 视角结果显示 SSIM 微升，PSNR 和 LPIPS 略退，替换面积损失明显。保留 `method_v1`，不将安全性代理的改善冒充整体效果提升。

## 问题定位

原先的射线检查只回答“当前网格是否挡住目标”，不能回答“网格是不是正确的物理表面”。因此，错误大平面也可能接收清晰的书本照片。

本轮独立核对发现：训练 SfM 点与 `clean_points.ply` 坐标一致，最大差异约 1.7e-6 世界单位；117 个训练相机的位姿与内参匹配准备后的模型。没有发现这两个坐标接口导致当前失效的证据。

用训练照片实际观测到的 SfM 点发射射线，过滤重投影误差超过 2 px 的观测后，496,969 个观测被接受，479,946 条射线与网格相交，其中 132,456 条在到达观测点之前超过 2% 的相对距离处就已相交。这是**训练轨迹深度矛盾统计**，不是真实错误表面率，也不能排除 SfM 本身的误差。

## 实现了什么

1. 只使用训练图中实际记录的点轨迹，不把所有点投到所有相机后假定它们可见，不使用留出图像生成风险。
2. 统计每个现有表面的提前相交证据。至少 16 个不同点、3 个不同相机支持矛盾，且提前相交占有效相交观测至少 80%，才触发约束；相对深度容差固定为 2%。
3. 对被判为高风险的整片表面保留原纹理，不逐三角面开孔；没有证据的区域维持原决定，不把“未知”判成“错误”。
4. 导出锁定来源，不再通过补洞把被拒绝的照片来源填回来。网格、法线、UV 和材质合并沿用已有验证流程。
5. 根审计绑定每块选择报告，重投影过滤阈值进入配置指纹，防止误混不同轮次选择。

阈值在查看本轮留出渲染前固定，没有按本轮留出分数搜索阈值。books 已参与前期开发，依然不能称为独立测试集。SfM 的官方全视图来源也没有因训练轨迹过滤而改变。

## 17 视角效果

与上一轮完全相同的 1024x680、无光照渲染和逐视角平均协议：

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| 原始 GenRecon | 9.842757 | 0.380327 | 0.707499 |
| 上一版纹理 method_v1 | 10.119301 | 0.394704 | 0.617241 |
| 轨迹约束消融 | 10.105464 | 0.395602 | 0.624351 |

相较上一版：PSNR -0.01384 dB，SSIM +0.000898，LPIPS +0.007110（变差）。PSNR 和 LPIPS 各仅在 7/17 个视角改善，SSIM 在 9/17 个视角改善。三版几何相同；本轮全部 17 个视角的可见性 mask 与原始模型一致。

| 覆盖代理 | 上一版 | 轨迹约束后 |
|---|---:|---:|
| 投影三角面数 | 237,719 | 192,948 |
| 投影面积（任意 SfM 单位平方） | 34.8576 | 24.4887 |
| 已选择的输入预测文字原子区域数 | 4,584 | 4,031 |

只保留约 70.25% 的原有投影面积。上述文字区域数来自输入检测，不是词数、GT 文字覆盖率或文字完整率。

## 看哪些图

以下均为：左留出参考、中上一版纹理、右轨迹约束消融。

- [00001](../output/strings360_books_texture_inputs_v2/track_guard_v2/comparison_previous/00001_reference_original_method.png)：错误前景平面上的书本投影消失，但原来错误的地面几何仍然挡住真实书本位置；不是恢复了书本。
- [00065](../output/strings360_books_texture_inputs_v2/track_guard_v2/comparison_previous/00065_reference_original_method.png)：部分原本清楚的书脊退回模糊纹理，显示安全约束造成的真实代价。

## 局限与后续判断

- 约束按 chunk 内表面统计，尚未共同约束预先关联的跨 chunk 平面，不能声称解决跨块一致性。
- 固定 2% 深度容差不是经过校准的错误概率；几何的轻微偏差也可能触发回退，撤回可读文字。
- 只限制纹理替换无法修复错误网格；继续提高 padding、超分分辨率或一味加强回退都没有直接解决该根因。
- 下一步应先区分原始 GenRecon 几何不适配与纹理方法本身的错误。在同一组训练轨迹上建立几何对应诊断，并补一个具有可靠几何的受控纹理实验，不能直接在这版上扩大网络训练。
- 仍缺文字 CER、GT 覆盖/完整率、真正的错误表面标注、传统纹理强基线与新场景验证。本轮不宣称发表级性能提升或最优方法。

## 代码与复现

核心：`nb_code/texture_reliability/track_guard.py`；采集与生成选择：`nb_code/audit_texture_track_support.py`；锁定导出与合并：`nb_code/export_track_guard_scene.py`。

`track_guard_v1` 是审查前的初步消融目录；`track_guard_v2` 补齐配置指纹、审计绑定与稀疏表面 ID 压缩。两者生成的数值选择数组已逐项确认完全一致。不要把 v1 当作今后运行的缓存模板。

两版完整 GLB 的 SHA-256 均为 `2497d7df5bbf4e63a1499c869c2265de52e5b40b26f168f3430aeed72a18412d`。v2 因此通过符号链接复用 v1 的渲染缓存，没有把缓存复用冒充独立重复实验。最终指标程序再次核对了 v2 GLB 与渲染报告哈希，报告在 [最终指标](../results/strings360_books/image_metrics_track_guard_v2/README.md)。[完整消融 GLB](../output/strings360_books_texture_inputs_v2/track_guard_v2/scene_track_guard.glb) 已导出，仍保持 1,047,972 个三角面。

```bash
# 输出必须是新目录；这些参数本轮没有根据留出结果调整。
.venv_strings/bin/python -m nb_code.audit_texture_track_support \
  --scene-dir output/strings360_books_texture_inputs_v2 \
  --prepared testdata/strings360_books_train_zup \
  --finalization output/strings360_books_texture_inputs_v2/method_v1/finalization_photo_v4.json \
  --output output/strings360_books_texture_inputs_v2/track_guard_new \
  --depth-rtol 0.02 --min-points 16 --min-cameras 3 \
  --contradiction-fraction 0.8 --max-reprojection-error 2

.venv_strings/bin/python -m nb_code.export_track_guard_scene \
  --scene-dir output/strings360_books_texture_inputs_v2 \
  --root output/strings360_books_texture_inputs_v2/track_guard_new
```

本轮日志位于 `results/strings360_books/logs/track_guard_v2.log`、`export_track_guard_v2.log` 与 `test_track_guard_final_verified.log`。最终 40 项定向回归全部通过，包含合成假前景射线、唯一点/多相机门槛、错误缓存绑定、指标和 CUDA 渲染测试；不代表整个仓库测试通过。这是开发消融，不自动进入训练或替换旧结果，当前没有相关任务留在后台。
