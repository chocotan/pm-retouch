# `SpatialColorMatchNet/v1` 离线空间语义 AI 追色算法原理与技术白皮书

本文档详述 [`ai_color_match`](../README.md)（`SpatialColorMatchNet/v1`，合同版本 `ai-color-match-v1`）的问题抽象、反对称恒等定理、3D 残差 LUT 与亮度-空间双边仿射网格联合参数化、三源混合监督机制、活性像素幅值比锁，以及端侧渲染控制流程。

---

## 1. 问题本质：从全局色彩统计到“空间语义 + 反对称参数化”追色

传统轻量化追色方案常将参考图压缩为 1D/3D 全局统计直方图并回归少量全局参数（曝光、白平衡、分离色调、全局 3D LUT）。尽管参数体积极小，这类做法存在三个本质缺陷：

1. **像素顺序置换不变性导致语义歧义**：纯颜色直方图打乱参考图的所有空间位置后预测结果几乎不变。模型无法分辨“青绿色来自参考图的调色 LUT，还是来自背景本身大片茂密树林”，一旦将该绿意无差别套用于室内人像皮肤，极易引起肤色发绿失真；
2. **缺乏全局与局域的解耦**：全局 3D LUT 可以刻画胶片曲线与非线性高光/阴影偏色，但难以对“天空降明加冷、人物提亮保暖”等空间选择性调色建立局部映射；
3. **缺少严格的“自参照恒等”代数保证**：普通端到端网络直接输出像素或独立 LUT，当用户选同一张图做参考（`reference == source`）或在极小调整下容易出现轻微底噪与整体灰雾漂移。

`SpatialColorMatchNet` 通过**双路径色彩映射参数化 + 反对称差分构造 + 在线 PETAL 风格与语义联合蒸馏**，在 **`1.78M` 参数 / `6.88 MB` FP32 ONNX / CPU 6 线程 `2.0~2.4 ms`** 的端侧约束内同时解决上述三个问题。

---

## 2. 反对称恒等定理与双路径空间色彩参数化

对应实现：[`src/arch.py`](../src/arch.py)。

### 2.1 双路径联合渲染方程（17³ 3D LUT + 8×16×16×12 双边仿射网格）

网络从归一化 `256×256` 原图 $X$ 与参考图 $R$ 联合预测两份紧致控制场，在任意全分辨率图像 $I_{\text{full}}$ 上执行无阻塞、零光晕的确定性像素渲染：

1. **全局 17³ 残差 3D LUT（`delta_lut` $\in [-0.45, +0.45]^{17\times 17\times 17\times 3}$）**：
   $$
   \text{LUT}(r,g,b) = \text{clip}\big(\text{LUT}_{\text{id}}(r,g,b) + \Delta\text{LUT}(r,g,b),\; 0,\; 1\big)
   $$
   经 R-fastest 布局的 **6-四面体插值**得到全局非线性基色 $C_{\text{lut}}(\mathbf{x}) = \text{TetraLUT}(I_{\text{full}}(\mathbf{x}))$。
2. **亮度-空间双边仿射网格（`bilateral_grid` $\in \mathbb{R}^{8\times 16\times 16\times 12}$）**：
   以像素归一空间坐标 $(u,v)$ 与引导亮度 $Y(\mathbf{x}) = 0.2126 R + 0.7152 G + 0.0722 B$ 为索引执行三线性采样，获得局部 $3\times 3$ 仿射残差矩阵 $\Delta W(\mathbf{x}) \in [-0.35, +0.35]^{3\times 3}$ 与偏置 $\mathbf{b}(\mathbf{x}) \in [-0.25, +0.25]^3$，完成局域空域精修：
   $$
   I_{\text{out}}(\mathbf{x}) = \text{clip}\Big(C_{\text{lut}}(\mathbf{x}) + \Delta W(\mathbf{x})\, C_{\text{lut}}(\mathbf{x}) + \mathbf{b}(\mathbf{x}),\; 0,\; 1\Big)
   $$

由于全分辨率原图 $I_{\text{full}}$ 直接引导四面体查找与双边三线性插值，所有锐利边缘、发丝与皮肤毛孔微观高频 100% 保持原貌，绝不引入图像超分卷积常见的边界振铃与模糊。

### 2.2 严格反对称恒等定理（$F(X, X) \equiv \text{Identity}$）

记编码器从 $X, R$ 分别提取的全局风格嵌入为 $g_s, g_r \in \mathbb{R}^{256}$，16×16 空间特征为 $S_s, S_r \in \mathbb{R}^{96\times 16\times 16}$：

- **全局反对称增量**：
  $$
  d_{\text{global}} = \big(W_q g_r - W_q g_s\big) + \frac{1}{2}\Big(\psi(g_s, g_r, g_r - g_s) - \psi(g_r, g_s, g_s - g_r)\Big)
  $$
  随后经**无偏置（`bias=False`）**线性组合形成 24 组基 LUT 权重，并由 $\tanh$ 映出 $\Delta\text{LUT}$。
- **空间自注意增量减法**：
  $$
  \Delta S_{\text{spatial}} = \text{CrossAttn}(S_s, S_r) - \text{CrossAttn}(S_s, S_s)
  $$
  拼接广播后的 $d_{\text{global}}$ 后，送入全程 **`bias=False`** 的 `grid_head`（`ReLU(0) = 0`、`tanh(0) = 0`）。

由此可见：当 $R \equiv X$ 时，$g_r = g_s$ 且 $S_r = S_s$ 逐比特成立，故 $d_{\text{global}} \equiv \mathbf{0}$、$\Delta S_{\text{spatial}} \equiv \mathbf{0}$，导出 ONNX 在任意图像与五档肤色纯色平场上均代数级严格满足：
$$
\max|\Delta\text{LUT}| = 0.0,\quad \max|\text{grid}| = 0.0,\quad \max|F(X,X) - X| = 0.0
$$

---

## 3. `SpatialColorMatchNet` 网络架构设计

对应实现：[`src/arch.py`](../src/arch.py)（导出参数量 `1,776,374`，FP32 ONNX 体积 `6.88 MB`，静态图 `Erf = BN = IN = GN = 0`）。

```mermaid
flowchart LR
    S["source (B,3,256,256)"] --> Enc["共享 ShuffleNetV2-1.0x 主干\n(导出前 FP64 无损折叠全部 BN)"]
    R["reference (B,3,256,256)"] --> Enc
    Enc --> Hist["Oklab 软三角直方图 + 4类语义均值 (60D)"]
    Enc --> C32["s32 全局池化 (464D)"]
    Hist --> Style["256D 风格嵌入 g_s / g_r"]
    C32 --> Style
    Style --> AntiG["反对称全局差异 + 24基混合 (bias=False)"]
    AntiG --> LUT["delta_lut (B,17,17,17,3)"]
    Enc --> C16["s16 语义交叉特征 (96x16x16)"]
    C16 --> Attn["余弦交叉注意力差 CrossAttn(S,R) - CrossAttn(S,S)"]
    AntiG --> GridHead["无偏置 3x3+1x1 Grid Head"]
    Attn --> GridHead
    GridHead --> Grid["bilateral_grid (B,8,16,16,12)"]
```

关键工程约束：
1. **Oklab 片段线性三角软直方图**：[`OklabSoftHistogram`](../src/arch.py) 在 `64×64` 上计算 Oklab 亮/色度三角软直方图（12 bins × 3 通道）、暗/亮调加权均值及内部 `16×16` 四类语义（`[皮肤, 人物发饰, 天空水面, 植被背景]`）加权色度锚点，全程仅使用 `Sub/Abs/Div/Clip`，零 `Exp/Sigmoid/Erf`。
2. **FP64 级 BatchNorm 折叠导出**：训练态借助 `ShuffleNet_V2_X1_0` BN 快速收敛，导出 ONNX 时 [`fold_all_conv_bn`](../src/arch.py) 以 `float64` 精度将全部 `BatchNormalization` 无损吸收进前序卷积核与偏置，保证 ONNX Runtime 与 PyTorch 数值误差 `< 7e-8`。

---

## 4. 三源混合监督与 Oklab 生理肤色保护罩

对应实现：[`src/teacher.py`](../src/teacher.py) 与 [`src/dataset.py`](../src/dataset.py)。

为了同时获得 Lightroom 专业预设曲线表现力与泛化空间语义感知，训练采用**四桶均衡配额**：

| 桶名 | 占比 | 素材来源 | 监督目标机理 |
|---|---:|---|---|
| `real_tst_strong` | `30%` | `ToneStyle/TST100K` | 真实摄影师 Lightroom 预设三元组，按 85% 原目标 + 15% 肤色保护兜底 |
| `real_portrait_weak` | `25%` | 公开高清人像集 | 轻中度成对风格迁移，避免只学极端夸张调色而压塌日常微调幅值 |
| `petal_semantic_kd` | `25%` | 人像 + 自然场景跨配对 | `PETAL` 1024D 风格空间蒸馏 + Oklab 生理肤色锥保护后的空间迁移图 |
| `hard_neg_identity` | `20%` | 40% 自参照 + 60% 同色空间裁剪扰动 | 锤炼模型分辨“结构改变但风格未变”的场景，防止盲从参考图内容分布 |

### Oklab 生理肤色保护罩（`apply_skin_hue_guardrail`）

当参考图包含大面积鲜艳树叶或霓虹色温导致教师输出可能把人像皮肤染青/染紫时，我们在生理皮肤掩码内将目标色度角钳位回人体肤色暖桃–琥珀色相锥 $[0.18, 1.05]\text{ rad}$，并对色度爆发施加 `min(C_tgt, 1.35 * C_src + 0.025)` 软约束：既完整保留参考图带来的受光影调对比与氛围冷暖，又守住自然通透的肤色底线。

---

## 5. 活性像素幅值比锁与多目标联合损失

对应实现：[`src/losses.py`](../src/losses.py)。总损失定义为：

$$
\mathcal{L} = 2.0\,\mathcal{L}_{\text{Oklab}} + 1.0\,\mathcal{L}_{\text{RGB}} + 1.5\,\mathcal{L}_{\text{skin}} + 1.20\,\mathcal{L}_{\text{amp}} + 0.8\,\mathcal{L}_{\text{grad}} + 0.03\,\mathcal{L}_{\text{TV}} + 0.12\,\mathcal{L}_{\text{sem}} + 0.20\,\mathcal{L}_{\text{KD}}
$$

其中最核心的突破是 **活性像素幅值比锁（`l_amp`）**：
- 仅用重建 L1 + 平滑 TV 训练时，模型面对弱对比与复杂背景容易采取“保守均值折中”策略（方向对，但调整幅值仅有教师的 49%~77%）；
- `l_amp` 严格围绕有效活跃变更像素（$\max_c |Y_c - X_c| \ge 3/255$ 且像素数 $\ge 64$）计算 $\text{SmoothL1}(d_{\text{pred}}^{\text{act}} / d_{\text{tgt}}^{\text{act}}, 1.0)$ 并以 `1.20` 权重监督，将 `ai_color_match_50` 实测幅值比 `ratio_med` 稳定推升至 **`0.885`**（`test191` **`0.880`**），同时保持硬负例误报 **`0.0%`**。

---

## 6. 推理滑块语义与实测基准汇总

对应推理实现：[`scripts/infer.py`](../scripts/infer.py) 与 [`scripts/benchmark.py`](../scripts/benchmark.py)。

1. **Tone / Color / SkinProtect 滑块物理映射**：渲染出基础追色图像后，在 Oklab 空间独立调节亮度迁移比例 `tone * strength` 与色度迁移比例 `color * strength`，并按 `skin_protect` 对生理肤色色相锥像素衰减色度偏移；
2. **公开基准实测数据（`ai_color_match_v1_r3 ep04`）**：
   - `TST2K` 盲测（98 组 Lightroom 三元组）：`ΔE76 = 9.21`（旧全局基线 `10.69`），余弦方向相似 `0.696`（旧基线 `0.483`）；
   - 空间反证：打乱参考图像素后 `shuffle_grid_max_diff = 0.1385`，左右色块互换双区空间差异 `8.67 u8`，自参照严格误差 `0.0`；
   - 端侧性能：`6.88 MB` FP32 ONNX，CPU 6 线程 `p50 = 2.03 ms / p95 = 2.44 ms`。
