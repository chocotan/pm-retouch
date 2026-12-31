# `nasolabial_folds` — `PM-Fold/Base/2` 法令纹修图模型

> 详细物理建模、网络数据流与损失公式见：[算法原理白皮书 (`docs/algorithm.md`)](docs/algorithm.md)

`11.21 MB` FP32 ONNX，作用于 `256×256` 下半脸对齐 ROI，面向高纹理保真的人像法令纹淡化。

---

## 效果展示

四列依次为：**`原图 | 0.5 档效果 | 1.0 满档效果 | 8× 符号差图 (1.0 - 原图)`**

![PM-Fold 公开集实拍效果对比](assets/showcase_public.jpg)

---

## 核心特点

- **物理光照分离**：使用 **Blender 5.3+ Cycles** 对 CC0 3D 人头雕塑 [`assets/portrait.glb`](assets/portrait.glb) 渲染多形态线性辐照度比率库，在线性空间乘性淡化鼻唇沟阴影，完整保留皮肤毛孔、胡茬与粉底纹理，避免糊化“塑料感”。
- **左右对称双分支**：左脸与镜像后的右脸共享权重，天然支持双侧独立强度调节并满足水平翻转等变。
- **严格边界保护**：经可编辑皮肤掩码与硬隔离约束，仅作用于目标皮肤区域，五官、嘴唇、眼镜、胡须及背景零渗色。

---

## 快速推理

```bash
pip install -e .

# 自动调用 MediaPipe 提取关键点执行单图推理
python nasolabial_folds/scripts/infer.py \
  --model nasolabial_folds/weights/pm_fold_base_2.onnx \
  --image ./photo.jpg \
  --strength 1.0 --out-dir ./outputs

# 使用 LaPa 标注推理
python nasolabial_folds/scripts/infer.py \
  --model nasolabial_folds/weights/pm_fold_base_2.onnx \
  --image ./data/lapa/LaPa/val/images/<id>.jpg \
  --landmarks ./data/lapa/LaPa/val/landmarks/<id>.txt \
  --labels ./data/lapa/LaPa/val/labels/<id>.png \
  --strength 1.0 --out-dir ./outputs
```

---

## 输入输出

| 方向 | 张量名 | 形状 | 类型 / 范围 | 说明 |
|---|---|---|---|---|
| 输入 | `rgb` | `[N, 3, 256, 256]` | `float32`, `[0, 255]` | 显示序 sRGB 下半脸对齐 ROI |
| 输入 | `editable` | `[N, 2, 256, 256]` | `float32`, `{0.0, 1.0}` | 左右互不重叠可见皮肤掩码（不含五官/眼周） |
| 输入 | `strength` | `[N, 2]` | `float32`, `[0.0, 1.0]` | 图像左右两侧独立淡化强度滑块 |
| 输出 | `image` | `[N, 3, 256, 256]` | `float32`, `[0, 255]` | 精修后 sRGB ROI |
| 输出 | `residual` | `[N, 3, 256, 256]` | `float32` | 差值 `image - rgb` |
| 输出 | `confidence` | `[N, 2, 256, 256]` | `float32`, `[0, 1]` | 左右沟槽定位概率 |

---

## 从零训练

以下命令均在仓库根目录（`pm-retouch/`）下执行：

### 1. 下载并校验公开数据集
```bash
python nasolabial_folds/scripts/download_datasets.py --list
python nasolabial_folds/scripts/download_datasets.py --dataset lapa --data-dir ./data
python nasolabial_folds/scripts/download_datasets.py --dataset ffhq --data-dir ./data --fetch-metadata
python nasolabial_folds/scripts/download_datasets.py --verify --data-dir ./data
```

### 2. 准备关键点与训练清单

支持 3 种关键点输入：
1. **LaPa 官方 106 点 + 语义标签**：官方压缩包自带 `landmarks/*.txt` 与 `labels/*.png`，开箱即用。
2. **MediaPipe 478 点**（适合 FFHQ / PPR10K 等无标注高清图）：
   ```bash
   pip install -e ".[landmarks]"
   python nasolabial_folds/scripts/extract_landmarks.py \
     --images-dir ./data/ffhq/images1024x1024 \
     --out-dir ./data/ffhq/mp478
   ```
3. **自备 194 点标注**：同名 `<文件名>.npy`（`(194, 2)`）或 `<文件名>.json`（`[[x, y], ...]`）放置在标注目录即可。

生成按人物/拍摄组严格隔离 `train` / `val` 的索引清单：
```bash
python nasolabial_folds/scripts/prepare_index.py \
  --lapa-dir ./data/lapa/LaPa \
  --mp478-images ./data/ffhq/images1024x1024 \
  --mp478-annos ./data/ffhq/mp478 \
  --out ./data/manifest.jsonl
```

### 3. 渲染 3D 光照比率库（需本机安装 Blender 5.3+）
```bash
blender --background --factory-startup --disable-autoexec --offline-mode \
  -noaudio --threads 16 \
  --python nasolabial_folds/scripts/render_blender_bank.py -- \
  --out ./data/blender_cycles_bank_v2 --num-rigs 256 --samples 24
```

### 4. 训练与验证
```bash
# 可选：开训前快速自检
python nasolabial_folds/src/train.py --preflight \
  --variant base_v2 \
  --manifest ./data/manifest.jsonl \
  --bank ./data/blender_cycles_bank_v2 \
  --out-dir ./runs/pm_fold_base_2

# 正式训练
python nasolabial_folds/src/train.py \
  --variant base_v2 \
  --manifest ./data/manifest.jsonl \
  --bank ./data/blender_cycles_bank_v2 \
  --out-dir ./runs/pm_fold_base_2 \
  --epochs 8 --batch-size 4 --workers 4 --max-steps-per-epoch 800 --lr 2.5e-4

# 基础功能与推理验证
python nasolabial_folds/scripts/benchmark.py --model nasolabial_folds/weights/pm_fold_base_2.onnx
```
