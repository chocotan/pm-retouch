# `ai_color_match` — `SpatialColorMatchNet/v1` 离线空间语义 AI 追色模型

> 深度算法推导、反对称恒等证明、17³ LUT + 双边仿射网格融合公式与损失设计请阅读：[**算法原理与技术白皮书 (`docs/algorithm.md`)**](docs/algorithm.md)

**核心规格**：`1,776,374` 参数 ｜ `6.88 MB` FP32 ONNX（`Erf=0`、`BN=0`、`IN=0`、`GN=0`）｜ `256×256` 双图推理 + 全分辨率确定性渲染 ｜ CPU 6 线程 ORT **`p50 = 2.03 ms / p95 = 2.44 ms`**。

---

## 公开基准集实拍效果展示（ToneStyle/TST2K）

五列依次为：**`原图 (TST2K) | 参考图 | AI Color Match (1.0 满档) | 摄影师 Lightroom 真值 (GT) | 4× |输出 - 原图|`**  
*(可见风格影调与氛围贴近参考图与 GT 方向，同时保留原生纹理清晰度，且 `F(X,X) === Identity` 严格零漂移)*

![AI Color Match 公开基准集效果展示](assets/showcase_public.jpg)

---

## 算法原理简述

详情见 [`docs/algorithm.md`](docs/algorithm.md)：

1. **反对称恒等架构（`SpatialColorMatchNet/v1`）**：
   - 采用无 BN 折叠 `ShuffleNetV2-1.0x` 提取 4 类语义概率（`皮肤 / 人物发饰 / 天空水面 / 植被背景`）、60 维 Oklab 软三角直方图（含语义均值）以及 `16×16` 空间特征；
   - 经**精确反对称全局差异 + 余弦交叉注意力差分（`CrossAttn(S,R) - CrossAttn(S,S)`）**驱动无偏置网络同时预测 **`17³` 残差 3D LUT** 与 **`8×16×16×12` 亮度-空间双边仿射网格**，保证任意图片或纯色平场自参照时 `ΔLUT = 0`、`grid = 0`（**严格零误差 `0.0`**）；
   - 真实空间感知：打乱参考图像素或互换左右色块布局会显式改变双边网格输出（`two_patch_spatial_diff = 8.67 u8`）。
2. **三源混合监督 + 生理肤色保护**：联合 `ToneStyle/TST100K` Lightroom 预设三元组、`JiacongFang/PETAL` 风格蒸馏与高清人像/自然场景跨内容配对，配合 Oklab 生理肤色相角锥 `[0.18, 1.05] rad` 保护罩，避免绿叶或霓虹参考图把人物肤色染偏。
3. **活性像素幅值比锁**：围绕 `>= 3 u8` 有效变化区域对齐风格迁移幅值比例（`ratio_med = 0.885`），在防过曝漂移的同时彻底摆脱传统 L1 回归保守偏淡的问题。

---

## 模型输入输出合同（`weights/ai_color_match.onnx`）

| 方向 | 张量名 | 形状 | 类型 / 范围 | 说明 |
|---|---|---|---|---|
| 输入 | `source` | `[B, 3, 256, 256]` | `float32`, `[0.0, 1.0]` | 显示序 RGB 待调色原图 |
| 输入 | `reference` | `[B, 3, 256, 256]` | `float32`, `[0.0, 1.0]` | 显示序 RGB 参考风格图 |
| 输出 | `delta_lut` | `[B, 17, 17, 17, 3]` | `float32`, `[-0.45, 0.45]` | R-fastest `[b, g, r, 3]` 全局 3D 残差 LUT |
| 输出 | `bilateral_grid` | `[B, 8, 16, 16, 12]` | `float32` | `[d_luma, y, x, 12]` 空间-亮度双边仿射网格（`9` 权重残差 + `3` 偏置） |

---

## 从下载数据集到训练与推理的完整步骤

以下命令均在仓库根目录（`pm-retouch/`）下执行：

### 1. 获取公开数据集与教师权重
```bash
pip install -e .

# 查看支持的公开数据集及官方源（TST100K, TST2K, PETAL, PPR10K, FFHQ, LaPa, FiveK）
python ai_color_match/scripts/download_datasets.py --list

# 1) 自动下载干净评测三元组 TST2K（100 组）与训练三元组子集 TST100K（按内容去重隔离 TST2K）
python ai_color_match/scripts/download_datasets.py --dataset tst2k --data-dir ./data
python ai_color_match/scripts/download_datasets.py --dataset tst100k --data-dir ./data

# 2) （可选）克隆 PETAL 仓库用于在线风格蒸馏；未配置时 train.py 也可使用内置程序调色回退直接运行
python ai_color_match/scripts/download_datasets.py --dataset petal --data-dir ./data

# 校验本地素材完整性
python ai_color_match/scripts/download_datasets.py --verify --data-dir ./data
```

### 2. 构建零泄漏、按内容组隔离的训练清单
```bash
python ai_color_match/scripts/prepare_index.py \
  --tst100k-dir ./data/tst100k \
  --tst2k-dir ./data/tst2k \
  --out ./data/ai_color_match_manifest.json
```
*(若额外准备了 `PPR10K` / `FFHQ` / `FiveK` 等高清素材，可附加 `--portraits-dir ./data/ppr10k/source --scenes-dir ./data/fivek` 一起纳入索引并自动与 `TST2K` 做 SHA-256 + 64-bit dHash 去重隔离。)*

### 3. 开训前校验（Preflight）与正式 FP32 训练
```bash
# 检查 forkserver pickle 安全（<20 MB）、60 步 Oracle 收敛、空间打乱敏感度、恒等零漂移与 ONNX 对齐
python ai_color_match/src/train.py --preflight \
  --manifest ./data/ai_color_match_manifest.json \
  --out-dir ./runs/ai_color_match_test \
  --no-petal

# 启动纯 FP32 完整训练（如已放入 PETAL style_encoder.pt / lut_model.pt，请传 --petal-dir ./data/petal）
python ai_color_match/src/train.py \
  --manifest ./data/ai_color_match_manifest.json \
  --petal-dir ./data/petal \
  --out-dir ./runs/ai_color_match_v1 \
  --epochs 16 --batch-size 12 --workers 4 --lr 3e-4
```

### 4. 基准测速、空间敏感度验证与全分辨率推理
```bash
# 验证 ONNX 算子纯净度、自参照严格 0.0、五肤色零偏、空间双区反证与 CPU 6 线程测速
python ai_color_match/scripts/benchmark.py \
  --model ai_color_match/weights/ai_color_match.onnx

# 对任意高清原图与参考图执行全分辨率追色渲染（支持强度/Tone/Color/肤色保护滑块）
python ai_color_match/scripts/infer.py \
  --model ai_color_match/weights/ai_color_match.onnx \
  --source ./source.jpg \
  --reference ./reference.jpg \
  --strength 1.0 --tone 1.0 --color 1.0 --skin-protect 0.65 \
  --out-dir ./outputs
```
