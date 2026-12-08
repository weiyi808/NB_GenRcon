# 伪表面遮挡定位与自由空间清理

## 本轮结论

**发现并改进了一类具体问题：原始重建中的伪表面挡住了本已存在的书本几何。** 仅退回原纹理没有作用，因为遮挡物仍在。现在根据训练点轨迹删除强矛盾的遮挡面，可以重新看到后面的书本。

完整 17 视角的 PSNR 和 LPIPS 改善，但 SSIM 下降、可见覆盖损失增加。这是有实际收益的候选改进，不是全面超过上一版或已完成所有碎片修复；上一版仍保留，不自动替换。

## 1. 具体问题在哪里

本轮先比较原始 PLY 与导出 GLB，而不是直接继续调纹理阈值。向训练图实际观测的 SfM 点发射射线，检查网格首次相交深度：

| 阶段 | 三角面 | 提前相交超过 2% | 滞后相交超过 2% |
|---|---:|---:|---:|
| 原始合并 PLY | 9,457,600 | 27.87% | 44.63% |
| 导出预览 GLB | 1,047,972 | 27.70% | 46.69% |

这两行是初步未加 2 px 重投影过滤的训练轨迹诊断，分母为各自有效相交射线，不是 GT 错误表面率。原始 PLY 的有效相交数为 492,000，GLB 为 491,758。

因此，问题在原始合并几何中已经存在，不能主要归因于 GLB 简化或 UV 烘焙。尚未进一步分离单 chunk 预测与跨 chunk 合并的责任，不能直接认定必须修改某个网络层。

在 `00001`，旧模型的巨大错误前景面既遮住真实书本，又接收了书本照片投影。上轮轨迹约束只让它退回模糊地面纹理；本轮移除被强证据反证的遮挡面后，后面的书本几何重新可见。这验证了该样例中的实际遮挡机制，而不只是锐度或颜色问题。

## 2. 修改了什么

- 使用训练图自身的 SfM 观测轨迹，而不是把任意点投到任意相机后假定可见；不使用留出 RGB 或文字 GT 决定删除范围。
- 删除门槛固定为：首次相交至少提前 10% 相对深度、至少 16 个不同点和 3 个不同相机支持、同一 chunk 内关联表面至少 80% 相交观测支持矛盾；先过滤重投影误差超过 2 px 的观测。
- 10% 用于针对明显的几何遮挡错误，而非上轮 2% 纹理回退的小深度偏差。在看本轮新留出渲染前已固定，没有按新分数搜索阈值；仍是工程阈值，并非校准概率。
- 仅过滤 GLB 三角索引。保留面的顶点、法线、UV0/UV1、图像二进制缓冲、材质、采样器和节点变换均验证未改写；不重新融合照片、不填孔、不生成新几何。
- 从 1,047,972 面中剔除 154,720 面，保留 893,252 面，约删除 14.76%。完整结果仍包含全场景所有未剔除的部分，不是只制作 chunk_007。

实现入口：`nb_code/carve_texture_free_space.py`；索引过滤核心：`nb_code/texture_reliability/glb_filter.py`。

这属于标准自由空间一致性思想的工程消融，不据此宣称新的论文贡献。SfM 的官方全视图来源、books 作为开发场景的限制均不改变。

## 3. 效果与代价

同一 17 个留出视角、1024x680、无光照、固定灰色背景；按视角求均值，无测试颜色拟合：

| 方法 | 全图 PSNR ↑ | 全图 SSIM ↑ | 全图 LPIPS ↓ | 模型可见比例 |
|---|---:|---:|---:|---:|
| 原始 GenRecon | 9.842757 | 0.380327 | 0.707499 | 83.04% |
| 上一版纹理 method_v1 | 10.119301 | 0.394704 | 0.617241 | 83.04% |
| 自由空间几何清理 | 10.294380 | 0.380825 | 0.565011 | 79.16% |

相对上一版：PSNR +0.1751 dB，LPIPS -0.05223，SSIM -0.01388；全图像素中平均失去覆盖 3.88 个百分点，没有新增覆盖。17 个视角中，PSNR 在 8 个、SSIM 在 5 个、LPIPS 在 10 个视角严格改善；不是每个视角都改善。

只用全图指标进行跨版本比较。清理后的共同可见域改变，不能将不同轮次的 masked PSNR/SSIM 直接横向比较，更不能靠删掉难区域后的 masked 分数声称全面更好。模型 mask 也不是真实前景 GT。

最终逐视角指标、PNG 哈希和依赖版本在 [指标报告](../results/strings360_books/image_metrics_free_space_geometry_verified/README.md) 及同目录 `metrics.json`。尚无文字 CER、GT 文字完整率或真实错误表面率。

## 4. 看哪些结果

- [00001 前后对比](../output/strings360_books_texture_inputs_v2/free_space_geometry_v2/comparison_verified/00001_reference_original_method.png)：左参考、中上一版、右清理版。书本不再被原来那片伪表面大面积遮挡，但背景和桌面缺失仍明显。
- [00065 前后对比](../output/strings360_books_texture_inputs_v2/free_space_geometry_v2/comparison_verified/00065_reference_original_method.png)：检查书脊、书本轮廓、桌面和空洞，不能只截清楚文字。
- [完整候选 GLB](../output/strings360_books_texture_inputs_v2/free_space_geometry_v2/scene_free_space.glb)：本轮唯一完整交付几何清理结果。没有覆盖 `method_v1` 或自采场景。

## 5. 验证与剩余问题

44 项定向测试通过，涵盖索引子集、空材质网格引用重映射、辅助 UV、纹理路由、并发发布禁止覆盖、源文件变更拒绝、指标和 CUDA 遮挡渲染。没有宣称整个仓库测试全部通过。

评测审查另修复了两项问题：现在必须核对渲染报告中的 PNG 哈希与 `visible_pixels`；精确匹配产生的无穷 PSNR 在 JSON 中显式编码为 `Infinity`，不能因严格 JSON 序列化失败而留下半成品目录。旧报告未改写，原始/上一版/清理版均另行生成 `heldout_eval17_hashed`，153 张相关 PNG 与各自初算渲染逐字节一致。

仍存在的缺点：整片表面删除偏粗，可能带走没有反证的区域、产生背景空洞或跨块缺口；它不能恢复原本缺失的几何，也没有消除书本自身的碎片和文字错贴。下一步应研究将剔除限制在训练观测真正支持的局部范围，而非继续扩大回退/删除；在覆盖和文字完整性门槛补齐前，不升级为稳定最终方法，也不进入网络训练。

## 复现

审计、清理输出必须使用新目录，不覆盖已有结果：

```bash
.venv_strings/bin/python -m nb_code.audit_texture_track_support \
  --scene-dir output/strings360_books_texture_inputs_v2 \
  --prepared testdata/strings360_books_train_zup \
  --finalization output/strings360_books_texture_inputs_v2/method_v1/finalization_photo_v4.json \
  --output output/strings360_books_texture_inputs_v2/free_space_audit_new \
  --depth-rtol 0.1 --min-points 16 --min-cameras 3 \
  --contradiction-fraction 0.8 --max-reprojection-error 2

.venv_strings/bin/python -m nb_code.carve_texture_free_space \
  --audit output/strings360_books_texture_inputs_v2/free_space_audit_new \
  --source output/strings360_books_texture_inputs_v2/method_v1/scene_photo_native.glb \
  --finalization output/strings360_books_texture_inputs_v2/method_v1/finalization_photo_v4.json \
  --output output/strings360_books_texture_inputs_v2/free_space_geometry_new
```

本轮最终 GLB 在 `free_space_geometry_v2`。`free_space_geometry_v1` 是 GLTF 库接口调试时的失败目录，不包含完整交付 GLB。

后续重算指标要使用新渲染器生成的哈希绑定报告。已有 `heldout_eval17_hashed` 可直接复用；旧 `heldout_eval17` 保留用于追溯，不要手改报告补哈希。渲染器为 `nb_code/render_strings_glb.py`，指标为 `nb_code/evaluate_strings_metrics.py`。

日志：`results/strings360_books/logs/raw_mesh_track_diagnosis.log`、`carve_free_space_v2.log`、`render_hash_migration_audit.log`、`image_metrics_free_space_geometry_verified.log`、`test_free_space_final.log`。本轮计算已结束，无训练或推理任务留在后台。
