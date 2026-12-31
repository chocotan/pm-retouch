# `ai_color_match` — 纯 Lightroom 空间语义追色模型

> 详细数学推导、反对称构造、预设解耦对比学习与双边抗光晕约束见：[算法原理白皮书 (`docs/algorithm.md`)](docs/algorithm.md)

`16.00 MB` FP32 ONNX，基于 `MobileNetV3-Large` + `17³ 3D LUT` + 双边仿射网格，全程基于纯 Adobe Lightroom 真实三元组从零训练，无需任何外部教师模型。

---

## 效果展示

五列依次为：**`原图 | 参考图 | AI Color Match v5 | 摄影师真值 (GT) | 4× |输出 - 原图|`**

![AI Color Match 公开基准集效果展示](assets/showcase_public.jpg)

---

## 核心特点

- **语义空间追色**：联合 `MobileNetV3-Large` 多尺度空间特征、Oklab 色相直方图与阶调交叉注意力，同时输出全局 `17³` 残差 3D LUT 与局部 `8×16×16×12` 双边仿射网格，兼顾整体影调与分区域色彩映射。
- **纯 Lightroom 三元组训练**：无需外部大模型教师，直接利用 `ToneStyle/TST100K` 进行内容与风格预设解耦训练，避免“绿树、黄花”等参考图固有景物色误染。
- **自参照严格恒等**：采用反对称特征构造，输入与参考相同时保证零改动（`F(X, X) === Identity`），并在大跨度冷暖迁移下稳定保护人像肤色与天空、植被自然色彩。

---

## 快速推理

```bash
pip install -e .

python ai_color_match/scripts/infer.py \
  --model ai_color_match/weights/ai_color_match.onnx \
  --source ./source.jpg \
  --reference ./reference.jpg \
  --strength 1.0 --tone 1.0 --color 1.0 --skin-protect 0.65 \
  --out-dir ./outputs
```

---

## 输入输出

| 方向 | 张量名 | 形状 | 类型 / 范围 | 说明 |
|---|---|---|---|---|
| 输入 | `source` | `[B, 3, 256, 256]` | `float32`, `[0.0, 1.0]` | 显示序 RGB 待调色原图 |
| 输入 | `reference` | `[B, 3, 256, 256]` | `float32`, `[0.0, 1.0]` | 显示序 RGB 参考风格图 |
| 输出 | `delta_lut` | `[B, 17, 17, 17, 3]` | `float32`, `[-0.45, 0.45]` | R-fastest `[b, g, r, 3]` 全局 3D 残差 LUT |
| 输出 | `bilateral_grid` | `[B, 8, 16, 16, 12]` | `float32` | `[d_luma, y, x, 12]` 空间-亮度双边仿射网格 |

---

## 从零训练

以下命令均在仓库根目录（`pm-retouch/`）下执行：

### 1. 下载公开数据集
```bash
# 查看支持的公开数据集及官方源
python ai_color_match/scripts/download_datasets.py --list

# 下载测评集 TST2K 与纯 Lightroom 训练集 TST100K（--train-contents 0 下载完整 100K）
python ai_color_match/scripts/download_datasets.py --dataset tst2k --data-dir ./data
python ai_color_match/scripts/download_datasets.py --dataset tst100k --data-dir ./data --train-contents 0
python ai_color_match/scripts/download_datasets.py --verify --data-dir ./data
```

### 2. 生成训练清单
```bash
python ai_color_match/scripts/prepare_index.py \
  --tst100k-dir ./data/tst100k \
  --tst2k-dir ./data/tst2k \
  --out ./data/ai_color_match_manifest.json
```

### 3. 训练与验证
```bash
# 可选：开训前快速自检
python ai_color_match/src/train.py --preflight \
  --manifest ./data/ai_color_match_manifest.json \
  --out-dir ./runs/ai_color_match_test

# 正式训练
python ai_color_match/src/train.py \
  --manifest ./data/ai_color_match_manifest.json \
  --out-dir ./runs/ai_color_match_lr100k_v5 \
  --epochs 16 --batch-size 12 --samples-per-epoch 8000 --workers 4 --lr 4e-4 --encoder-lr-scale 0.35

# 基础功能与推理验证
python ai_color_match/scripts/benchmark.py --model ai_color_match/weights/ai_color_match.onnx
```
