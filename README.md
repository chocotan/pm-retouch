# PM-Retouch

自研轻量化、高纹理保真的人像精修与空间语义追色 ONNX 模型及完整开源训练代码库。

---

## 模型列表

| 模块 | 目录 | 大小 | 简介 | 算法文档 |
|---|---|---:|---|---|
| **法令纹 (Nasolabial Folds)** | [`nasolabial_folds/`](nasolabial_folds/) | `11.21 MB` | 3D 物理光照分离迁移，保留毛孔胡茬纹理 | [算法白皮书](nasolabial_folds/docs/algorithm.md) |
| **AI 空间追色 (AI Color Match)** | [`ai_color_match/`](ai_color_match/) | `16.00 MB` | 纯 Lightroom 反对称空间语义追色（`17³ LUT + 双边网格`） | [算法白皮书](ai_color_match/docs/algorithm.md) |
| **AI 面部流畅 (Face Fluency)** | [`face_fluency/`](face_fluency/) | `9.80 MB` | 100% 无教师路线 A（`solvePnP` + Hu 局部流形 + Tang 最小弯曲光流） | [算法白皮书](face_fluency/docs/algorithm.md) |

---

## 快速开始

安装依赖（桌面端/服务端推理与训练入口请分别进入各模块 `README.md`）：

```bash
pip install -e .

# 1. 法令纹精修推理
python nasolabial_folds/scripts/infer.py \
  --model nasolabial_folds/weights/pm_fold_base_2.onnx \
  --image ./photo.jpg --strength 1.0 --out-dir ./outputs

# 2. AI 空间追色推理
python ai_color_match/scripts/infer.py \
  --model ai_color_match/weights/ai_color_match.onnx \
  --source ./source.jpg --reference ./reference.jpg --out-dir ./outputs

# 3. AI 面部流畅推理与测速
python face_fluency/scripts/benchmark.py --model face_fluency/weights/face_fluency_flow_20270102.onnx
python face_fluency/scripts/infer.py \
  --model face_fluency/weights/face_fluency_flow_20270102.onnx \
  --image ./portrait.jpg --landmarks-npy ./portrait_lm194.npy --strength 1.0 --out-dir ./outputs
```

完整数据集获取、索引构建与从零训练说明见：
- [`nasolabial_folds/README.md`](nasolabial_folds/README.md)
- [`ai_color_match/README.md`](ai_color_match/README.md)
- [`face_fluency/README.md`](face_fluency/README.md)

---

## 开源协议

- **源代码与脚本**：基于 [GNU General Public License v3.0 (GPL-3.0)](LICENSE) 开源发布。
- **内置 3D 资产**：[`nasolabial_folds/assets/portrait.glb`](nasolabial_folds/assets/portrait.glb) 采用 CC0-1.0 公共领域贡献授权。
- **外部公开数据集**：FFHQ、CelebAMask-HQ、LaPa、EasyPortrait、PPR10K、MIT-Adobe FiveK、ToneStyle/TST100K 及 ToneStyle/TST2K 需遵循各自上游授权协议与发布方使用条款。
