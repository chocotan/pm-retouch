# `face_fluency` — 无教师面部轮廓流畅模型（路线 A）

> 详细数学推导、OpenCV `solvePnP` 姿态解耦、Hu (ESWA 2021) 局部仿射算子流形与 Tang (ACM MM 2021) 最小弯曲网格求解见：[算法原理白皮书 (`docs/algorithm.md`)](docs/algorithm.md)

`9.80 MB` 静态 FP32 ONNX（`Erf=BN=IN=GN=0`，CPU 6 线程 `8.91 ms`），基于 `ContourFlowUNet` + 无 BN `LiteSASA` 结构亲和注意力，全程 **100% 无商业教师、零非商 3DMM 资产** 训练。推理仅预测低频二维反向位移场 $(\Delta x, \Delta y)$，放大至 4K/8K 原图做单次 `remap` 重采样，完整保留皮肤毛孔、发丝与原始光影，并原生支持连续强度调节（$\alpha \in [0, 1.5]$，`0` 网格折叠）。

---

## 效果展示

五列依次为：**`原图 | Face Fluency (α=1.0) | Face Fluency (α=1.5) | 预测光流场 | 8× |输出 - 原图|`**（注意瓷砖缝、门框、窗格等背景直线在 `α=1.5` 下依然笔直无弯折）：

![Face Fluency 公开测试集效果展示](assets/showcase_public.jpg)

---

## 核心特点

- **100% 无商业教师、零非商 3D 资产**：仅使用公开人像（FFHQ / PPR10K / CelebAMask-HQ / EasyPortrait）与纯开源数学引擎（OpenCV `solvePnP` + NumPy/SciPy 稀疏 SPD 求解），无 BFM/FLAME 协议约束。
- **双层几何目标构造（不改本人骨相，只去凹凸折角）**：
  - **高频局部凹凸**：亚像素 RGB 皮肤剪影提取 + 局部二次弧曲率突变门控 + 四区单向解剖约束（太阳穴只填不削、颧弓/下颌只收不扩、面颊凹填凸削）；
  - **宏观比例与 3/4 侧脸解耦**：OpenCV `solvePnP` 3D 姿态分桶 + 27 个刚性上中颅骨锚点下的 Hu (ESWA 2021) 局部 kNN Mean-Shift 流形（绝不做全局均值回归，光滑圆/鹅蛋脸自动保持零误伤）。
- **背景直线零弯折 & 五官零漂移**：离线 `128×128` 活动子域 Tang (ACM MM 2021) 最小弯曲网格求解 ($E_l + w_r E_r + w_b E_{\text{biharm}}$) 配合 6 个独立五官多边形硬锚定、外耳保护与紧致 Dirichlet 零边界，结合网络端无 BN `LiteSASA` 注意力与 `support_dilate_k=5` 软支持门，保证 `zero_mask === 0.0`、五官保护区误差 `0.0 u8`、`α=1.5` 下 `0` 折叠。
- **原生 4K/8K 零模糊 & 极速端侧部署**：`9.80 MB` 纯 FP32，`Erf=BN=IN=GN=0`，CPU 6 线程中位推理耗时 `8.91 ms`。

---

## 快速推理与校验

```bash
pip install -e .

# 1. ONNX 算子体检、零掩码不变量、雅可比防折叠与 CPU 6 线程测速
python face_fluency/scripts/benchmark.py \
  --model face_fluency/weights/face_fluency_flow_20270102.onnx

# 2. 4K/8K 原图面部流畅推理（alpha 支持 [0.0, 1.5] 连续调节）
python face_fluency/scripts/infer.py \
  --model face_fluency/weights/face_fluency_flow_20270102.onnx \
  --image ./portrait.jpg \
  --landmarks-npy ./portrait_lm194.npy \
  --strength 1.0 \
  --out-dir ./outputs
```

---

## 输入输出规范

| 方向 | 张量名 | 形状 | 类型 / 范围 | 说明 |
|---|---|---|---|---|
| 输入 | `input` | `[1, 4, 512, 512]` | `float32` | 前 3 通道为 Umeyama 对齐的 RGB `[-1.0, 1.0]`；第 4 通道为 45 点轮廓环 × 前景掩码 `[0.0, 1.0]` |
| 输出 | `flow` | `[1, 2, 512, 512]` | `float32` | 半画幅归一化反向位移场 `(dx, dy)`，`1.0 = 256 px512`（推理按 `0.5 * W` 缩放重采样） |

配对对齐模板：[`weights/face_fluency_flow.template.bin`](weights/face_fluency_flow.template.bin)（194×2 float32 小端序，SHA-256 `b35c16b1bc6a6555...`）。

---

## 核心模块索引

| 文件 | 职责 |
|---|---|
| [`src/route_a.py`](src/route_a.py) | `solvePnP` 3D 姿态估计、Hu (2021) 局部相似不变 kNN 流形、曲率门控与 Tang (2021) `128×128` 最小弯曲 SPD 网格求解器 |
| [`src/silhouette.py`](src/silhouette.py) | 26 类解析（分离 `softmax[:22]` / `sigmoid[22:26]`）、64 测站亚像素 RGB 皮肤剪影提取与 6 器官独立多边形钉死 |
| [`src/model.py`](src/model.py) | `ContourFlowUNet`（CoordConv Pre-Act ResUNet + `LiteCBAM` + 无 BN `LiteSASA` + `support_dilate_k=5` + 解析高斯平滑） |
| [`src/losses.py`](src/losses.py) | 置信度加权解耦 Charbonnier EPE、方向余弦、强瑕疵 RMS 幅值锁、多尺度流梯度、雅可比折叠惩罚与流畅脸死区 Hinge |
| [`src/geometry.py`](src/geometry.py) | 142/194 点 Umeyama 相似对齐、45 点轮廓环光栅化、半画幅反向重采样与雅可比行列式校验 |
| [`scripts/fit_route_a.py`](scripts/fit_route_a.py) | 在训练集划分子集上拟合路线 A 局部平滑流形银行 (`route_a_manifold.npz`) |
