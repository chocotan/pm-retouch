# `nasolabial_folds` — `PM-Fold/Base/2` 法令纹自主修图模型

> 深度算法推导、物理建模、网络数据流与损失公式请阅读：[**算法原理与技术白皮书 (`docs/algorithm.md`)**](docs/algorithm.md)

**核心规格**：`2,928,856` 参数 ｜ `11.21 MB` FP32 ONNX（`Erf=0`、`BN=0`）｜ `256×256` 下半脸 ROI ｜ CPU 6 线程 ORT **`p50 = 10.8~12.9 ms / p95 = 15.6~18.0 ms`**。

---

## 公开数据集实拍效果展示（LaPa 验证集）

四列依次为：**`原图 (LaPa val) | PM-Fold/Base/2 (0.5 档) | PM-Fold/Base/2 (1.0 满档) | 8× 符号差图 (1.0 - 原图)`**  
*(琥珀色表示阴影提亮，中性灰表示零改动，可直观看到毛孔/胡茬完整保留且五官、嘴唇、眼镜、胡须及脸颊外围零渗色)*

![PM-Fold 公开集实拍效果对比](assets/showcase_public.jpg)

---

## 算法原理简述

详情见 [`docs/algorithm.md`](docs/algorithm.md)：

1. **物理光照可乘分离**：将鼻唇沟暗影视为 3D 几何凹陷导致的低频线性辐照度衰减，使用 **Blender 5.3+ Cycles** 对 CC0 3D 人头雕塑 [`assets/portrait.glb`](assets/portrait.glb) 的 4 种鼻唇沟形态（全长深沟、上段短浅、宽缓柔和、中段调制）渲染 `256` 组原生线性 EXR 辐照度比率 $R_{\text{3D}}$，在线性 sRGB 空间迁移到真实人脸 ROI，原生毛孔与胡茬作乘性载波完整保留。
2. **无偏置镜像对称双分支网络 (`PM-Fold/Base/2`)**：
   - 局部均值去直流 + 全程 `bias=False`，保证任意肤色纯色平场 **DC 漂移 = 0.00 u8**；
   - 左脸与镜像翻转后的右脸共享同一组 U-Net 权重，天然支持双侧独立滑块并满足水平翻转等变；
   - 输出解耦为 `±48 u8` 宽频照度修正 `light` 与 `±3 u8` 全分辨率细节 `detail`，经 `weight = (0.15·skin + 0.85·confidence)·strength` 门控聚焦沟槽，并由 `torch.where` 对非可编辑区域实现 `0.00 u8` 硬隔离。
3. **物理差分联合训练**：结合物理注入差分恢复、弱小目标比例锁（`weak_ratio`）、13 px 横向谷深相对约束、残差一阶梯度纹理保真（`texture`）与非沟槽静默区强清洁约束，无需“人工磨皮伪造干净图”即可直接利用高清真实人像收敛。

---

## 模型输入输出合同（`weights/pm_fold_base_2.onnx`）

| 方向 | 张量名 | 形状 | 类型 / 范围 | 说明 |
|---|---|---|---|---|
| 输入 | `rgb` | `[N, 3, 256, 256]` | `float32`, `[0, 255]` | 显示序 sRGB 下半脸对齐 ROI |
| 输入 | `editable` | `[N, 2, 256, 256]` | `float32`, `{0.0, 1.0}` | 左右互不重叠可见皮肤掩码（不含五官/眼周） |
| 输入 | `strength` | `[N, 2]` | `float32`, `[0.0, 1.0]` | 图像左侧、图像右侧独立淡化强度滑块 |
| 输出 | `image` | `[N, 3, 256, 256]` | `float32`, `[0, 255]` | 精修后 sRGB ROI |
| 输出 | `residual` | `[N, 3, 256, 256]` | `float32` | 精确符号差值 `image - rgb` |
| 输出 | `confidence` | `[N, 2, 256, 256]` | `float32`, `[0, 1]` | 与滑块无关的左右沟槽定位概率 |

---

## 从下载数据集到训练与推理的完整步骤

以下命令均在仓库根目录（`pm-retouch/`）下执行：

### 1. 获取并校验公开数据集
```bash
# 查看支持的公开人像数据集（LaPa, FFHQ, PPR10K, CelebAMask-HQ）及官方入口
python nasolabial_folds/scripts/download_datasets.py --list

# 生成目标目录与获取说明（FFHQ 支持加 --fetch-metadata 自动拉取官方元信息）
python nasolabial_folds/scripts/download_datasets.py --dataset lapa --data-dir ./data
python nasolabial_folds/scripts/download_datasets.py --dataset ffhq --data-dir ./data --fetch-metadata
python nasolabial_folds/scripts/download_datasets.py --dataset ppr10k --data-dir ./data

# 校验本地已下载图片数量
python nasolabial_folds/scripts/download_datasets.py --verify --data-dir ./data
```

### 2. 构建去重且严格隔离训练/验证集的索引清单
```bash
python nasolabial_folds/scripts/prepare_index.py \
  --lapa-dir ./data/lapa/LaPa \
  --out ./data/manifest.jsonl
```
*（如已为 FFHQ / PPR10K 准备好 194 点关键点 `.npy`/`.json`，可附加 `--lm194-images <图片目录> --lm194-annos <标注目录>` 联合构建清单。）*

### 3. 使用 Blender 5.3+ Cycles 渲染 3D 光照比率库
使用仓库内附带的 CC0 3D 人头雕塑 `nasolabial_folds/assets/portrait.glb`（需本机已安装 Blender 5.3+）：
```bash
blender --background --factory-startup --disable-autoexec --offline-mode \
  -noaudio --threads 16 \
  --python nasolabial_folds/scripts/render_blender_bank.py -- \
  --out ./data/blender_cycles_bank_v2 --num-rigs 256 --samples 24
```

### 4. 开训前校验（Preflight）与正式 FP32 训练
```bash
# 检查数据读取、forkserver pickle 安全（<20 MB）、五肤色零偏、零滑块/零掩码旁路、Step-0 梯度与 ONNX 对齐
python nasolabial_folds/src/train.py --preflight \
  --variant base_v2 \
  --manifest ./data/manifest.jsonl \
  --bank ./data/blender_cycles_bank_v2 \
  --out-dir ./runs/pm_fold_base_2

# 启动完整 FP32 训练（每 4 轮及末轮自动保存 EMA 权重与 ONNX）
python nasolabial_folds/src/train.py \
  --variant base_v2 \
  --manifest ./data/manifest.jsonl \
  --bank ./data/blender_cycles_bank_v2 \
  --out-dir ./runs/pm_fold_base_2 \
  --epochs 8 --batch-size 4 --workers 4 --max-steps-per-epoch 800 --lr 2.5e-4
```

### 5. 基准验证与单图推理
```bash
# 验证预训练 ONNX 算子纯净度、不变量及 CPU 6 线程推理速度
python nasolabial_folds/scripts/benchmark.py \
  --model nasolabial_folds/weights/pm_fold_base_2.onnx

# 对单张人像执行推理（输出 retouched_roi.png、compare.jpg 与羽化回贴后的 retouched_full.png）
python nasolabial_folds/scripts/infer.py \
  --model nasolabial_folds/weights/pm_fold_base_2.onnx \
  --image ./data/lapa/LaPa/val/images/<id>.jpg \
  --landmarks ./data/lapa/LaPa/val/landmarks/<id>.txt \
  --labels ./data/lapa/LaPa/val/labels/<id>.png \
  --strength 1.0 --out-dir ./outputs
```
