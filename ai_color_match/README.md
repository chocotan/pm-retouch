# `ai_color_match` — `SpatialColorMatchNet/v5` 纯 Lightroom 离线空间追色模型

> 深度算法推导、反对称恒等证明、内容–风格预设解耦对比学习与双边抗光晕约束请阅读：[**算法原理与技术白皮书 (`docs/algorithm.md`)**](docs/algorithm.md)

**核心规格**：`MobileNetV3-Large` + `48 基 17³ LUT` + `8×16×16×12 双边网格`（`4,169,788` 参数 ｜ `16.00 MB` FP32 ONNX，`Erf=0, BN=0, IN=0, GN=0`）｜ 零泄漏 `TST2K-200` 实测 **`ΔE76 = 7.634`（传统全局基线胜率 `86.5%`）、`cos_med = 0.7755`、`ratio_med = 0.8861`、`skin_dL_med = -0.035`** ｜ CPU 6 线程 ORT **`p50 = 2.32~3.45 ms / p95 = 3.06~3.74 ms`**。

---

## 公开基准集实拍效果展示（ToneStyle/TST2K）

五列依次为：**`原图 (TST2K) | 参考图 | AI Color Match v5 (1.0 满档) | 摄影师 Lightroom 真值 (GT) | 4× |输出 - 原图|`**  
*(纯 Adobe Lightroom 100K 训练、零外部教师模型；人像肤色通透不漂白、天空青蓝无紫偏、且 `F(X,X) === Identity` 严格零漂移)*

![AI Color Match 公开基准集效果展示](assets/showcase_public.jpg)

---

## 核心技术亮点（`v5`）

详情见 [`docs/algorithm.md`](docs/algorithm.md)：

1. **反对称恒等 + 双路径协同渲染（`SpatialColorMatchNet/v5`）**：
   - 采用 FP64 无损折叠的 `MobileNetV3-Large` 骨干提取空间语义特征，联合 **111 维 12 色相扇区 Oklab 软直方图**与**阶调分层 16×16 交叉注意力**，通过严格反对称构造驱动 **`17³` 残差 3D LUT** 与 **`8×16×16×12` 双边仿射网格**；
   - 任意照片与五档纯色平场自参照时 `ΔLUT = 0`、`grid = 0`（**严格零误差 `0.0`**），同时保持真实空间布局敏感度（`two_patch_spatial_diff = 11.41 u8`）。
2. **纯 Adobe Lightroom 四桶配额 + 内容/风格解耦**：
   - 无需任何外部大模型教师，仅凭 `ToneStyle/TST100K` 自动构建跨内容重调色（`A_q + B_p -> A_p`）与**同预设跨内容恒等锁（`A_p + B_p -> A_p`）**，辅以显式预设解耦对比损失，有效防止“黄花/绿林参考图误染固有色”；
   - 结合 3D LUT 直接监督（`2.2`）+ 双边网格空间平滑惩罚与 Oklab 自然色区保真，在大跨度冷暖迁移下显著抑制发丝与高反差边缘光晕。
3. **活性像素幅值比锁 + 双向肤色防偏稳态**：
   - 围绕 `>= 3 u8` 有效改变像素锁定迁移幅值（`ratio_med = 0.8861`），同时以对称肤色明度铰链锁住 `skin_dL_med = -0.035`（既不死白漂白，也不压暗发闷）。

---

## 模型输入输出合同（`weights/ai_color_match.onnx`）

| 方向 | 张量名 | 形状 | 类型 / 范围 | 说明 |
|---|---|---|---|---|
| 输入 | `source` | `[B, 3, 256, 256]` | `float32`, `[0.0, 1.0]` | 显示序 RGB 待调色原图 |
| 输入 | `reference` | `[B, 3, 256, 256]` | `float32`, `[0.0, 1.0]` | 显示序 RGB 参考风格图 |
| 输出 | `delta_lut` | `[B, 17, 17, 17, 3]` | `float32`, `[-0.45, 0.45]` | R-fastest `[b, g, r, 3]` 全局 3D 残差 LUT |
| 输出 | `bilateral_grid` | `[B, 8, 16, 16, 12]` | `float32` | `[d_luma, y, x, 12]` 空间-亮度双边仿射网格（`ΔW ∈ ±0.25`, `b ∈ ±0.18`） |

---

## 从下载数据集到训练与推理的完整步骤

以下命令均在仓库根目录（`pm-retouch/`）下执行：

### 1. 获取公开数据集（纯 Lightroom 三元组，无需下载教师模型）
```bash
pip install -e .

# 查看支持的公开数据集及官方源（TST100K, TST2K, 可选 PPR10K, FFHQ, LaPa, FiveK）
python ai_color_match/scripts/download_datasets.py --list

# 下载零泄漏评测集 TST2K（200 组）与纯 Lightroom 训练集 TST100K（--train-contents 0 下载完整 100K）
python ai_color_match/scripts/download_datasets.py --dataset tst2k --data-dir ./data
python ai_color_match/scripts/download_datasets.py --dataset tst100k --data-dir ./data --train-contents 0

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
*(自动对 `TST2K` 执行 SHA-256 + 64-bit dHash 防泄露硬隔离，并按原图内容分组拆分 `train/val`。)*

### 3. 开训前校验（Preflight）与纯 FP32 完整训练
```bash
# 检查 forkserver pickle 安全（<20 MB）、60 步 Oracle 收敛、空间打乱敏感度、恒等零漂移与 ONNX 对齐
python ai_color_match/src/train.py --preflight \
  --manifest ./data/ai_color_match_manifest.json \
  --out-dir ./runs/ai_color_match_test

# 启动纯 FP32 完整训练（MobileNetV3-Large 差分学习率 0.35× + 预设解耦 + 四桶采样）
python ai_color_match/src/train.py \
  --manifest ./data/ai_color_match_manifest.json \
  --out-dir ./runs/ai_color_match_lr100k_v5 \
  --epochs 16 --batch-size 12 --samples-per-epoch 8000 --workers 4 --lr 4e-4 --encoder-lr-scale 0.35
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
