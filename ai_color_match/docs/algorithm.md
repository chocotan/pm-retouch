# `SpatialColorMatchNet/v5` 离线空间语义 AI 追色算法原理与技术白皮书

本文档详述 [`ai_color_match`](../README.md)（`SpatialColorMatchNet/v5`，合同版本 `ai-color-match-v1`）的问题抽象、反对称恒等定理、`MobileNetV3-Large` 多尺度语义编码、3D 残差 LUT 与亮度-空间双边仿射网格联合参数化、纯 Lightroom 内容–风格解耦训练体系，以及全分辨率端侧渲染与控制流程。

---

## 1. 问题本质：从全局色彩统计到“内容–预设解耦 + 空间追色”

传统轻量化追色方法通常将参考图压缩为一维直方图或全局仿射参数。这类方法在真实修图工作流中有三大硬伤：

1. **固有色 vs 调色预设混淆**：如果参考图背景里有大面积金黄花海或翠绿树林，纯统计特征无法判断“黄色是花瓣固有色，还是摄影师施加了偏黄预设”，套用到绿色森林或室内人像时极易染黄或染绿；
2. **缺乏全局与局域映射的协同**：全局 3D LUT 能精准描述非线性胶片曲线与分色调偏色，但难以对“天空加冷加青、人物保持暖润”等局部影调关系做细粒度表达；如果空间网格平滑约束不足，又容易在高反差发丝或散景边缘出现光晕（halo）；
3. **缺少严格的“自参照恒等”代数保证**：普通回归网络在 `reference == source` 时常遗留轻微色偏与底噪漂移。

`SpatialColorMatchNet/v5` 通过 **`MobileNetV3-Large` + 111 维 Oklab 2D 色相扇区特征 + 48 基 `17³` LUT + 阶调交叉注意力双边网格 + 纯 Lightroom 同预设跨内容解耦与恒等锁**，在 **`4.17M` 参数 / `16.00 MB` FP32 ONNX / CPU 6 线程 `2.3~3.7 ms`** 下同时解决上述问题。

---

## 2. 反对称恒等定理与双路径空间色彩参数化

对应实现：[`src/arch.py`](../src/arch.py)。

### 2.1 双路径联合渲染方程（17³ 3D LUT + 8×16×16×12 双边仿射网格）

网络从归一化 `256×256` 原图 $X$ 与参考图 $R$ 联合预测两份紧致控制场，在任意全分辨率图像 $I_{\text{full}}$ 上执行确定性高频无损渲染：

1. **全局 17³ 残差 3D LUT（`delta_lut` $\in [-0.45, +0.45]^{17\times 17\times 17\times 3}$）**：
   $$
   \text{LUT}(r,g,b) = \text{clip}\big(\text{LUT}_{\text{id}}(r,g,b) + \Delta\text{LUT}(r,g,b),\; 0,\; 1\big)
   $$
   经 R-fastest 布局的 **6-四面体插值**得到全局非线性基色 $C_{\text{lut}}(\mathbf{x}) = \text{TetraLUT}(I_{\text{full}}(\mathbf{x}))$。全局 3D LUT 承担主色调与色相曲线迁移，物理上彻底杜绝空间块状光晕。
2. **亮度-空间双边仿射网格（`bilateral_grid` $\in \mathbb{R}^{8\times 16\times 16\times 12}$）**：
   以像素归一空间坐标 $(u,v)$ 与引导亮度 $Y(\mathbf{x}) = 0.2126 R + 0.7152 G + 0.0722 B$ 为索引执行三线性采样，获得局部 $3\times 3$ 仿射残差矩阵 $\Delta W(\mathbf{x}) \in [-0.25, +0.25]^{3\times 3}$ 与偏置 $\mathbf{b}(\mathbf{x}) \in [-0.18, +0.18]^3$：
   $$
   I_{\text{out}}(\mathbf{x}) = \text{clip}\Big(C_{\text{lut}}(\mathbf{x}) + \Delta W(\mathbf{x})\, C_{\text{lut}}(\mathbf{x}) + \mathbf{b}(\mathbf{x}),\; 0,\; 1\Big)
   $$

### 2.2 严格反对称恒等定理（$F(X, X) \equiv \text{Identity}$）

记编码器从 $X, R$ 提取的 256D 风格嵌入为 $g_s, g_r$，16×16 空间阶调语义特征为 $S_s, S_r \in \mathbb{R}^{96\times 16\times 16}$：

- **全局反对称增量**：
  $$
  d_{\text{global}} = \big(W_q g_r - W_q g_s\big) + \frac{1}{2}\Big(\psi(g_s, g_r, g_r - g_s) - \psi(g_r, g_s, g_s - g_r)\Big)
  $$
  经**无偏置（`bias=False`）**线性组合形成 48 组基 LUT 权重，由 $\tanh$ 映出 $\Delta\text{LUT}$。
- **空间交叉注意力差分**：
  $$
  \Delta S_{\text{spatial}} = \text{CrossAttn}(S_s, S_r) - \text{CrossAttn}(S_s, S_s)
  $$
  拼接广播后的 $d_{\text{global}}$ 后送入全程 **`bias=False`** 的 `grid_head`（`ReLU(0) = 0`、`tanh(0) = 0`）。

当 $R \equiv X$ 时，$g_r = g_s$ 且 $S_r = S_s$ 逐比特成立，导出 ONNX 在任意照片与五档纯色肤色平场上均代数级严格满足：
$$
\max|\Delta\text{LUT}| = 0.0,\quad \max|\text{grid}| = 0.0,\quad \max|F(X,X) - X| = 0.0
$$

---

## 3. `SpatialColorMatchNet/v5` 网络架构设计

对应实现：[`src/arch.py`](../src/arch.py)（导出参数量 `4,169,788`，FP32 ONNX 体积 `16.00 MB`，静态图 `Erf = BN = IN = GN = 0`）。

```mermaid
flowchart LR
    S["source (B,3,256,256)"] --> Enc["共享 MobileNetV3-Large 主干\n(5×5 DWConv + SE, 导出 FP64 折叠 BN)"]
    R["reference (B,3,256,256)"] --> Enc
    Enc --> Hist["Oklab 111D 软直方图\n(1D三角+3阶调+12×2D色相扇区+4语义)"]
    Enc --> C32["s32 mean+std 池化 (320D)"]
    Hist --> Style["256D 风格嵌入 g_s / g_r"]
    C32 --> Style
    Style --> AntiG["反对称全局差异 + 48基 LUT 混合 (bias=False)"]
    AntiG --> LUT["delta_lut (B,17,17,17,3)"]
    Enc --> C16["s16 + 4类语义 + 阶调 Oklab 条件 (96×16×16)"]
    C16 --> Attn["余弦交叉注意力差 CrossAttn(S,R) - CrossAttn(S,S)"]
    AntiG --> GridHead["无偏置 3×3+1×1 Grid Head"]
    Attn --> GridHead
    GridHead --> Grid["bilateral_grid (B,8,16,16,12)"]
```

关键工程设计：
1. **111 维 12 色相扇区 Oklab 直方图**：[`OklabSoftHistogram`](../src/arch.py) 在 `64×64` 上计算 1D Oklab 软直方图（`36D`）、全局均值/标准差/暗中亮三调锚点（`15D`）、**12 组 2D 色相扇区（$a^*, b^*$ 联合方向，精确区分天青蓝 vs 紫罗兰、冷灰 vs 暖桃，`48D`）** 以及内部 4 类语义均值（`12D`），全程仅用基础加减乘除与开方裁剪，零 `Erf/Exp/Atan2/Sin/Cos`。
2. **阶调分层 16×16 空间注意力条件**：`sp_proj` 将 `MobileNetV3-Large` 的 `112ch` 语义特征与 `16×16` 4 类语义概率、Oklab 色值及暗/中/亮三阶调权重融合，有效切断参考图紫偏阴影向亮部天空的跨区串色。
3. **FP64 无损 BatchNorm 折叠**：[`fold_all_conv_bn`](../src/arch.py) 递归将 `Conv2dNormActivation` 与 `InvertedResidual` 中的全部 `BatchNorm2d` 吸收进前序卷积核，保证 PyTorch 与 ORT 数值偏差 `< 1.1e-7`。

---

## 4. 纯 Lightroom 100K 四桶配额与内容–风格解耦机制

对应实现：[`src/dataset.py`](../src/dataset.py) 与 [`src/losses.py`](../src/losses.py)。

完全摆脱第三方大模型教师依赖，直接依托 `ToneStyle/TST100K` 真实摄影师 Adobe Lightroom 三元组构建**四桶配额**：

| 桶名 | 占比 | 配对构造 `(Source, Reference, Target)` | 训练作用 |
|---|---:|---|---|
| `real_tst_strong` | `42%` | `(A_raw, B_p, A_p)` | 基础跨内容 Lightroom presets 追色拟合 |
| `real_tst_cross_preset` | `30%` | `(A_q, B_p, A_p)` | 同图已调色再迁移（消除已有偏色后再套用新风格） |
| `same_preset_cross_content` | `13%` | 严格同后缀校验 `(A_p, B_p, A_p)` / 互换 | **内容–风格恒等锁**：同预设不同内容输入强制输出零偏移 |
| `hard_neg_identity` | `15%` | 40% 自参照 + 60% 同图空间裁剪/翻转 | 结构扰动不变性约束，防止把内容布局当风格 |

---

## 5. 多目标防偏色与防光晕联合损失

对应实现：[`src/losses.py`](../src/losses.py)：

$$
\begin{aligned}
\mathcal{L} ={}& 2.0\,\mathcal{L}_{\text{Oklab}} + 1.0\,\mathcal{L}_{\text{RGB}} + 1.5\,\mathcal{L}_{\text{skin}} + 1.20\,\mathcal{L}_{\text{amp}} + 1.5\,\mathcal{L}_{\text{hue}} + 2.0\,\mathcal{L}_{\text{skin\_bias}} \\
& + 1.2\,\mathcal{L}_{\text{foliage}} + 1.2\,\mathcal{L}_{\text{sky}} + 2.2\,\mathcal{L}_{\text{lut\_aux}} + \mathcal{L}_{\text{grid\_smooth}} + 0.8\,\mathcal{L}_{\text{grad}} + 0.12\,\mathcal{L}_{\text{sem}} + 0.25\,\mathcal{L}_{\text{disentangle}}
\end{aligned}
$$

四大核心突破项：
1. **内容–风格预设解耦对比损失（$\mathcal{L}_{\text{disentangle}}$）**：在严格验证同一预设后缀的 `(B_p, A_p)` 对上拉近 $\text{style}(B_p) \leftrightarrow \text{style}(A_p)$，在同内容不同预设 `(A_{\text{raw}}/A_q, A_p)` 上推远，并辅以批内 InfoNCE，彻底教会编码器分离“黄花/绿树本身颜色”与“调色预设”。
2. **自然生态色域保真（$\mathcal{L}_{\text{foliage}}, \mathcal{L}_{\text{sky}}$）与双向肤色明度稳态（$\mathcal{L}_{\text{skin\_bias}}$）**：在 Oklab 绿叶区（$s_a<-0.025, s_b>0.020, t_a<-0.008$）与蓝青天空区（$t_b<-0.035$）同时约束最终输出与 `delta_lut` 单独输出，阻止植被偏黄与天空紫偏；对皮肤均值的 $\Delta L^*$ 施加对称铰链惩罚（`±0.012`），消除传统方案的人像漂白或压暗问题。
3. **3D LUT 主导 + 双边网格抗光晕正则（$\mathcal{L}_{\text{lut\_aux}}, \mathcal{L}_{\text{grid\_smooth}}$）**：直接监督纯 3D LUT 渲染结果（`2.2`），并对 `bilateral_grid` 施加空间 TV（`0.60`）、空间 L2 梯度（`3.00`）、空间方差（`0.60`）与能量（`0.45`）约束，保留合法区域微调能力（`two_patch_diff = 11.41 u8`）的同时抑制高反差边缘环状晕染。
4. **活性像素幅值比锁（$\mathcal{L}_{\text{amp}}$）**：围绕 $\ge 3\text{ u8}$ 活跃改变像素锁定幅值比例，使 `ratio_med` 达到 **`0.886`**（彻底克服温和回归发灰问题）。

---

## 6. 推理滑块语义与零泄漏公开基准实测

对应推理实现：[`scripts/infer.py`](../scripts/infer.py) 与 [`scripts/benchmark.py`](../scripts/benchmark.py)。

- **Oklab 物理滑块控制**：支持在全分辨率输出后独立调节 `strength`、亮度权重 `tone`、色度权重 `color` 与 Oklab 生理色相锥肤色保护 `skin_protect`；
- **零泄漏 `ToneStyle/TST2K`（200 组 Lightroom 真值）实测（`v5`）**：
  - `ΔE76` 中位 **`7.634`**（vs 200B 全局基线 `10.296`，**胜率 `86.5%`**）
  - `MAE` 中位 **`12.097 u8`**（vs 200B 全局基线 `16.745 u8`，**胜率 `71.5%`**）
  - 变化方向余弦 `cos_med = 0.7755`（`p10 = 0.3339`），幅度比 `ratio_med = 0.8861`
  - 全集人像肤色明度偏差 `skin_dL_med = -0.035`（几乎零偏）
  - 空间证伪：`shuffle_grid_max_diff = 0.0801`，双块空间差异 `11.41 u8`，自参照误差 **`0.0`**，CPU 6 线程 `p50 = 2.32~3.45 ms` / `p95 = 3.06~3.74 ms`。
