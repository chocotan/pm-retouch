# `PM-Fold/Base/2` 法令纹自主修图算法原理与技术白皮书

本文档详述 [`nasolabial_folds`](../README.md)（`PM-Fold/Base/2`，合同版本 `PM-Fold/1`）的物理建模思想、3D 光照数据合成机理、无偏置对称网络架构、物理差分联合损失以及 ROI 推理与保护流程。

---

## 1. 问题本质：3D 折痕阴影 vs 高频肤质纹理

传统人脸修皱模型常采用图像平滑滤波或图像到图像的端到端覆盖，容易在消去法令纹时一并抹平毛孔、胡茬与粉底质感，形成“塑料磨皮带”，或在光照变化下引入整片肤色漂移。

在光学成像层面，法令纹（鼻唇沟）的成因是**鼻翼外侧至嘴角之间的 3D 表面几何凹陷**在环境光、主光、补光与轮廓光共同照射下产生的**局部低频辐照度衰减**（有时伴随外侧颊嵴的轻微高光反射），而皮肤毛孔、汗毛、胡茬与细纹底纹则是高频反照率（albedo）纹理，与 3D 几何凹陷在物理上**可乘性分离**：

$$
I_{\text{linear}}(\mathbf{x}) = A(\mathbf{x}) \cdot E_{\text{3D}}(\mathbf{x})
$$

其中 $A(\mathbf{x})$ 为真实皮肤的高频微观反照率载波，$E_{\text{3D}}(\mathbf{x})$ 为 3D 几何起伏造成的物理辐照度分布。修淡法令纹的理想目标，等价于在保持 $A(\mathbf{x})$ 原封不动的前提下，将凹陷处的辐照度从深沟几何状态还原至浅缓几何状态——这正是 `PM-Fold` 围绕 **Blender 3D 线性辐照度比率建模 + 物理差分学习** 构建的根本出发点。

---

## 2. Blender 5.3+ Cycles 3D 多形态光照比率库与线性 sRGB 迁移

对应实现：[`scripts/render_blender_bank.py`](../scripts/render_blender_bank.py) 与 [`src/blender_transfer.py`](../src/blender_transfer.py)。

1. **多形态 3D 雕塑形变（4 种物理形态）**
   - 基于 CC0-1.0 静态人头雕塑网格 [`assets/portrait.glb`](../assets/portrait.glb) 的 `FoldShallow_ScreenLeft` / `FoldShallow_ScreenRight` 形态键（Shape Keys），在渲染时沿鼻翼到嘴角归一纵坐标 $t \in [0, 1]$ 动态构建 4 类真实鼻唇沟几何形态：
     - `deep_full`：全长深度法令纹（幅度系数 $1.00\sim1.45$）；
     - `short_upper`：上段短浅型（上 $55\%$ 区间余弦平滑衰减至 $0$）；
     - `broad_soft`：宽缓柔和型（幅度系数 $0.55\sim0.85$）；
     - `mid_modulated`：中段非对称起伏型（沿 $t$ 做 $\cos(2\pi t)$ 调制，左右可独立深度）。
2. **Cycles 物理路径追踪（256 组光位、角度与皮肤材质）**
   - 在正交相机下覆盖航向角 `yaw ∈ [-24.5°, +24.5°]`、俯仰角 `pitch ∈ [-10.5°, +10.5°]`、圆盘主光/柔光补光/轮廓光方位与色温、皮肤粗糙度（`0.42~0.78`）及高光反射（`0.20~0.60`）。
   - 对每一组灯位分别渲染**深沟几何**与**浅平几何**两帧原生 FP32 线性 Rec.709 `OPEN_EXR`，计算像素级逐通道线性辐照度比率（钳位在 $[0.45, 1.65]$ 并经支持域高斯羽化融合）：
     $$
     R_{\text{3D}}(\mathbf{x}) = \text{clamp}\left(\frac{I_{\text{linear}}^{\text{deep}}(\mathbf{x})}{\max(I_{\text{linear}}^{\text{shallow}}(\mathbf{x}), 10^{-3})},\; 0.45,\; 1.65\right)
     $$
   - 注意 $R_{\text{3D}}(\mathbf{x})$ 在阴影沟槽内 $< 1.0$（加深），而在颊嵴受光反射面自然允许 $> 1.0$（轻微高光变暗对应反向提升立体感），从而天然带出真实 3D 光影起伏。
3. **跨人像相似仿射对齐与线性 sRGB 载波迁移**
   - 训练阶段通过每侧 `(鼻翼点, 嘴角点)` 两点相似变换将 3D 比率图对齐到任意真实人脸（LaPa / FFHQ / PPR10K）的 `256×256` 下半脸 ROI；
   - 先把真实皮肤 RGB 反变换至**线性 sRGB 空间**，乘以 $1 + \alpha (R_{\text{3D}} - 1)$ 后再编回 sRGB 空间并同步施加曝光、色温与微弱光学柔化，最后在可观测未过曝像素集合 $\mathcal{V}$ 上记录精确注入残差 $\Delta = I_{\text{injected}} - I_{\text{base}}$。真实皮肤原有的毛孔、雀斑与胡茬均作为乘性载波完整保留。
   - 若未加载外部 Cycles 库，[`src/relight.py`](../src/relight.py) 提供解析正交漫反射浮雕光照作为后备补充。

---

## 3. `PM-Fold/Base/2` 网络架构设计

对应实现：[`src/arch.py`](../src/arch.py)（参数量 `2,928,856`，FP32 ONNX 体积 `11.21 MB`，无 `Erf` 与 `BatchNormalization`）。

```mermaid
flowchart LR
    RGB["rgb (N,3,256,256)"] --> Mirror["左右镜像批量合并\n[rgb, flip(rgb)]"]
    ED["editable (N,2,256,256)"] --> Mirror
    Mirror --> Contrast["8x 局部均值去直流\ncontrast = (rgb - up(pool8(rgb))) / 16"]
    Contrast --> Enc["4级无偏置 PreAct ResUNet\n(256 -> 128 -> 64 -> 32)"]
    Enc --> Ctx["_Context 宽频阴影模块\n(32x16x8 多尺度光照感受野)"]
    Ctx --> Dec["解码器 y2(64x64) -> y0(256x256)"]
    Dec --> Loc["locator -> confidence [0,1]"]
    Dec --> Light["illumination -> light ±48 u8 (64->256双线性)"]
    Dec --> Tex["texture -> fine ±3 u8 (256全分辨)"]
    Loc --> Gate["门控融合 weight =\n(0.15·skin + 0.85·confidence) · strength"]
    Light --> Gate
    Tex --> Gate
    Gate --> Out["torch.where(weight>0,\nclamp(rgb + correction), rgb)"]
```

五大核心结构设计：

1. **全对比度通路零偏置（`bias=False`）**：从 `stem`、`down1..3`、`context`、`decode` 到三个预测头的所有卷积均禁用 `bias`，输入先经 `rgb - up(avg_pool2d(rgb, 8))` 去直流提取局部对比度（`_Context` 内部则采用 `rgb8 - up(avg_pool2d(rgb8, 4))` 宽频对比度）。在任何纯色皮肤（任意肤色）上特征张量恒为零，`LeakyReLU(0.1)` 与 `tanh` 原点映零，代数上保证**五肤色平场零色偏（`DC = 0.00 u8`）**。
2. **双侧参数共享与严格镜像等变**：将左半脸与水平翻转后的右半脸拼为 batch 维并入同一组权重 `_predict(views, masks)`，再将右侧输出翻转还原。只要左右滑块同步互换，模型预测与水平翻转严格等变。
3. **双分支物理频率解耦**：
   - `light`（`tanh * 48.0 u8`，输出于 `64×64` 再双线性上采 4×）：负责宽域低频阴影提亮与颊嵴微调，天然不糊毛孔；`Base/2` 将上限从 `Base/1` 的 `±32` 放宽至 `±48 u8` 以覆盖重度深沟的真实影调动态范围。
   - `fine / detail`（`tanh * 3.0 u8`，输出于 `256×256` 全分辨率）：负责补足细微折痕的锐利过渡，上限锁定 `±3 u8` 防止过磨皮肤质感。
4. **强定位软聚焦门控（`Base/2` 升级）**：门控权重采用 `weight = (0.15 * skin + 0.85 * confidence) * strength`。其中 `0.85 * confidence` 将网络修正高度聚焦到定位头识别的真法令纹处，抑制光滑脸颊的宽域低频晕染；同时保留 `0.15 * skin` 微量通路，避免极浅、极细弱正例被门控偏置一刀切死。
5. **不可 Edit 像素零旁路**：对 `editable == 0` 或 `strength == 0` 的区域，经 `torch.where(weight > 0, ...)` 硬返回原图 `rgb`，确保鼻翼、嘴唇、眼周与背景像素 **100% 零改动（`0.00 u8` 泄漏）**。

---

## 4. 物理差分与多目标联合损失

对应实现：[`src/losses.py`](../src/losses.py) 与 [`src/train.py`](../src/train.py)。

真实人脸数据集天生自带或深或浅的原生法令纹，不存在天然成对的“无纹真值图”。本算法不靠人工强行磨皮造假目标，而是通过**物理注入差分**与**局部几何相对对比度**联合约束：

1. **物理注入差分恢复（`_injection`）**：同一张真实人脸输入 `base` 与注入 Blender 3D 阴影后的 `injected = base + delta`，监督两者残差之差趋近反号注入量：
   $$
   \mathcal{L}_{\text{restore}} = \left\|\big(R(I_{\text{injected}}, s) - R(I_{\text{base}}, s)\big) - (-s \cdot \Delta)\right\|_1
   $$
   由于仅在可观测像素差上对齐，网络在不依赖“干净无纹假设”的前提下，精确学到给定深度阴影该反向补偿多少亮度与 3D 立体感。
2. **弱小尾部分层比例锁（`weak_ratio`）**：针对 `< 3 u8` 或 `< 40 px` 的浅细法令纹，引入有符号投影能量比 `dot(observed, target) / (energy(target) + 0.25)` 的 `SmoothL1` 损失，防止小目标梯度被强样本淹没。
3. **13 px 横向谷深相对约束（`contrast_band`）**：对每侧真实法令纹，对比两侧正常脸颊与沟底的 13 px 水平剖面深度 $K$，要求衰减比例 $d / (K \cdot s)$ 维持在合理自然区间，防止纹路消失不足或过度拉平。
4. **高频纹理一阶梯度保真（`texture`）**：对可编辑区域残差场的 $x / y$ 相邻一阶差分 $\nabla_x R, \nabla_y R$ 施加 `0.25` 权重 L1 约束，迫使模型主要依靠光滑 `light` 场去阴影，保护原生毛孔与胡茬不糊边。
5. **非沟槽静默区清洁与代数守恒（`quiet` / `offset` / `dc` / `flip` / `slider`）**：
   - 在非支持域静默皮肤上对 `F.relu(|R| - 0.10)` 施加 `1.2` 权重罚与每侧均值 `DC <= 0.10 u8` 约束；
   - 同步约束 `flip` 左右镜像一致、`slider` 随滑块线性缩放、`flat_dc` 五肤色纯色零漂移及 `protect` / `closed` 严格零输出。

---

## 5. ROI 对齐、五官硬保护与全图推理回贴

对应实现：[`src/observer.py`](../src/observer.py) 与 [`scripts/infer.py`](../scripts/infer.py)。

1. **刚性归一化 ROI**：基于双眼中心连线做旋转水平校正，按脸宽与鼻翼–嘴角锚点框缩放至标准 `256×256` 下半脸 ROI，确保不同分辨率与歪头角度下的空间尺度一致。支持三套关键点拓扑直接映射到同一标准 ROI：
   - **LaPa-106**（`observe_annotated`）：双眼中心 `74 / 83`、鼻尖 `54`、鼻翼 `57 / 63`、嘴角 `84 / 90`、唇中 `98`、下颌 `0..32`；
   - **MediaPipe-468/478**（`observe_mp478`，开源 [`scripts/extract_landmarks.py`](../scripts/extract_landmarks.py)）：瞳心 `468 / 473`（无虹膜时取眼廓均值）、鼻尖 `1`、鼻翼 `98 / 327`、嘴角 `61 / 291`、唇中 `14`、下巴 `152`；
   - **194 点扩展标注**（`observe_lm194`）：左/右眉 `0..8 / 9..17`、左/右眼 `18..35 / 36..53`（眼廓均值 `18:26` 与 `36:44`）、鼻尖 `57`、左/右鼻翼 `63 / 70`、左/右嘴角 `73 / 83`、唇中 `98`、下颌 `109..141`、额头发际线 `142..163`。
2. **多层解剖学硬保护（`editable` 构建）**：
   - 语义人脸皮肤区域与关键点轮廓五官保护（眉、眼、鼻梁/鼻翼与鼻中线 `±2 px`、上下唇与口腔）经 `5×5` 膨胀隔离；
   - 眼周椭圆隔离区（以瞳心为中心 `0.22W × 0.16W`），彻底隔绝下眼睑与鱼尾纹误触；
   - 对全图回贴时，在 ROI 边缘做 `5×5`（`σ=1.0`）高斯软羽化融合，消除切片接缝。
3. **推理规格**：静态输入 `256×256` FP32 ONNX，6 线程 CPU ONNX Runtime 实测 `p50 = 10.8~12.9 ms`、`p95 = 15.6~18.0 ms`，可流畅运行于桌面端与移动端 CPU 推理管线。
