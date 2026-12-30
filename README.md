# PM-Retouch

自研轻量化、高纹理保真的人像精修模型与基于 3D 物理光照模拟的端到端训练代码库（面向端侧与桌面端高速 FP32 ONNX 推理）。

---

## 自主模型清单

| 功能模块 | 子目录 | 架构与规格 | 模型体积 (FP32 ONNX) | CPU 6 线程推理延迟 | 状态 | 算法原理文档 |
|---|---|---|---:|---:|---|---|
| **法令纹 (Nasolabial Folds)** | [`nasolabial_folds/`](nasolabial_folds/) | `PM-Fold/Base/2`（`2.93M` 参数，`256×256` ROI） | `11.21 MB` | `p50 10.8~12.9 ms` / `p95 15.6~18.0 ms` | 已发布 | [算法原理白皮书](nasolabial_folds/docs/algorithm.md) |

---

## 核心技术特点

- **3D 物理光照 + 线性 sRGB 载波迁移**：联合公开高清人像集（`LaPa` / `FFHQ` / `PPR10K`）与 **Blender 5.3+ Cycles** 多形态 3D 线性辐照度比率库（`256` 组多光源、多俯仰视角与多形态参数），在线性光照空间完成乘性阴影调节，彻底保留皮肤毛孔、胡茬与粉底纹理，避免传统平铺磨皮带来的塑料感。
- **零偏置对称架构与代数级安全边界**：对比度主干全程禁用 `bias`，保证五档肤色零色偏（`flat_dc = 0.00 u8`）、`strength = 0` 或 `editable = 0` 时严格全零输出、左右镜像严格等变，且非皮肤/五官区域硬保护 `0.00 u8` 越界泄漏。
- **纯 FP32 端侧友好算子**：禁用 `Erf` 与 `BatchNormalization`，ONNX 与 PyTorch 数值误差 `< 3.1e-5`，CPU 6 线程 10~18 ms 完成单次推理。
- **全流程可复现**：每个模型子目录自包含数据集准备、清单索引、Blender 3D 数据渲染、训练（含 Preflight 校验）、基准测速与单图推理回贴完整脚本。

---

## 快速开始（`nasolabial_folds`）

完整使用文档见 [`nasolabial_folds/README.md`](nasolabial_folds/README.md)，算法机理详述见 [`nasolabial_folds/docs/algorithm.md`](nasolabial_folds/docs/algorithm.md)。

```bash
pip install -e .

# 1. 校验预训练 ONNX 算子规范、五肤色零漂移与 CPU 6 线程推理延迟
python nasolabial_folds/scripts/benchmark.py \
  --model nasolabial_folds/weights/pm_fold_base_2.onnx

# 2. 查看公开数据集获取指引与目录校验
python nasolabial_folds/scripts/download_datasets.py --list
```

## 开源协议

- **源代码与脚本**：基于 [GNU General Public License v3.0 (GPL-3.0)](LICENSE) 开源发布。
- **内置 3D 资产**：[`nasolabial_folds/assets/portrait.glb`](nasolabial_folds/assets/portrait.glb) 采用 CC0-1.0 公共领域贡献授权。
- **外部公开数据集**：FFHQ、CelebAMask-HQ、LaPa、EasyPortrait、PPR10K 等第三方数据集需遵循各自上游授权协议与发布方使用条款。
