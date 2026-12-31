# PM-Retouch

自研轻量化、高纹理保真的人像精修与空间语义追色模型及端到端训练代码库（面向端侧与桌面端高速 FP32 ONNX 推理）。

---

## 自主模型清单

| 功能模块 | 子目录 | 架构与规格 | 模型体积 (FP32 ONNX) | CPU 6 线程推理延迟 | 状态 | 算法原理文档 |
|---|---|---|---:|---:|---|---|
| **法令纹 (Nasolabial Folds)** | [`nasolabial_folds/`](nasolabial_folds/) | `PM-Fold/Base/2`（`2.93M` 参数，`256×256` ROI） | `11.21 MB` | `p50 10.8~12.9 ms` / `p95 15.6~18.0 ms` | 已发布 | [算法原理白皮书](nasolabial_folds/docs/algorithm.md) |
| **AI 空间追色 (AI Color Match)** | [`ai_color_match/`](ai_color_match/) | `SpatialColorMatchNet/v5`（`MobileNetV3-Large`，`4.17M` 参数，`48 基 17³ LUT + 8×16×16×12 双边网格`） | `16.00 MB` | `p50 2.32~3.45 ms` / `p95 3.06~3.74 ms` | 已发布 | [算法原理白皮书](ai_color_match/docs/algorithm.md) |

---

## 核心技术特点

- **3D 物理光照 + 线性 sRGB 载波迁移（法令纹）**：联合公开高清人像集（`LaPa` / `FFHQ` / `PPR10K`）与 **Blender 5.3+ Cycles** 多形态 3D 线性辐照度比率库（`256` 组多光源、多俯仰视角与多形态参数），在线性光照空间完成乘性阴影调节，彻底保留皮肤毛孔、胡茬与粉底纹理，避免传统平铺磨皮带来的塑料感。
- **纯 Lightroom 反对称空间语义追色（AI Color Match v5）**：升级 `MobileNetV3-Large` 骨干、111 维 12 色相扇区 Oklab 直方图、阶调交叉注意力与 `17³ 3D LUT + 双边仿射网格`，完全脱离外部教师模型，仅凭 `ToneStyle/TST100K` 真实 Lightroom 三元组即可完成**内容–风格预设解耦与同预设恒等锁**；数学上保证**自参照严格恒等（`F(X,X) === 0.0`）**，在未见 `TST2K-200` 上取得 **`ΔE76 = 7.634`（传统基线胜率 `86.5%`）、`skin_dL = -0.035`** 的高质量迁移。
- **纯 FP32 端侧友好算子与零偏置安全边界**：全程禁用 `Erf`、`BatchNormalization`、`InstanceNormalization` 与 `GroupNormalization`，五档肤色纯色零漂移（`0.00 u8`），CPU 6 线程 `2~18 ms` 完成单次推理。
- **全流程可复现**：每个模型子目录自包含数据集准备、零泄漏清单索引、训练（含 Preflight 校验）、基准测速与高清推理完整脚本。

---

## 快速开始

完整模块文档请见 [`nasolabial_folds/README.md`](nasolabial_folds/README.md) 与 [`ai_color_match/README.md`](ai_color_match/README.md)。

```bash
pip install -e .

# --- 法令纹 (PM-Fold/Base/2) ---
python nasolabial_folds/scripts/benchmark.py --model nasolabial_folds/weights/pm_fold_base_2.onnx
python nasolabial_folds/scripts/download_datasets.py --list

# --- AI 空间追色 (SpatialColorMatchNet/v5) ---
python ai_color_match/scripts/benchmark.py --model ai_color_match/weights/ai_color_match.onnx
python ai_color_match/scripts/download_datasets.py --list
python ai_color_match/scripts/infer.py --source ./source.jpg --reference ./ref.jpg --out-dir ./outputs
```

## 开源协议

- **源代码与脚本**：基于 [GNU General Public License v3.0 (GPL-3.0)](LICENSE) 开源发布。
- **内置 3D 资产**：[`nasolabial_folds/assets/portrait.glb`](nasolabial_folds/assets/portrait.glb) 采用 CC0-1.0 公共领域贡献授权。
- **外部公开数据集**：FFHQ、CelebAMask-HQ、LaPa、EasyPortrait、PPR10K、MIT-Adobe FiveK、ToneStyle/TST100K 及 ToneStyle/TST2K 等第三方数据集需遵循各自上游授权协议与发布方使用条款。
