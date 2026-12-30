# `nasolabial_folds` — `PM-Fold/Base/2`

Autonomous, physics-based nasolabial fold retouching model (`2,928,856` params, `11.21 MB` FP32 ONNX, `256×256` lower-face ROI, CPU 6-thread ORT `p50=12.9 ms / p95=18.0 ms`).

---

## Visual Showcase (Public LaPa Validation Portraits)

Columns: **`Original (LaPa val) | PM-Fold/Base/2 (0.5) | PM-Fold/Base/2 (1.0) | 8× Signed Diff`**

![PM-Fold Public Showcase](assets/showcase_public.jpg)

---

## Architecture & Safety Contract (`PM-Fold/Base/2`, `PM-Fold/1`)

- **Bias-free Pre-Act ResUNet (`src/arch.py`)**: Zero bias in contrast layers guarantees exact `0.00 u8` DC color shift on all skin tones (`SKIN_RGB`).
- **Dual-branch output**: Wide-band illumination relief (`light`, `±48 u8`) + full-resolution fine detail (`detail`, `±3 u8`), gated by `weight = (0.15 * skin + 0.85 * confidence) * strength`.
- **Signed 3D Cycles Physics (`scripts/render_blender_bank.py` & `src/blender_transfer.py`)**: Multi-morph (`deep_full`, `short_upper`, `broad_soft`, `mid_modulated`) Blender 5.3+ Cycles linear-irradiance ratios (`256` rigs) applied in linear sRGB so pores, stubble, and cheek-ridge shading stay natural.
- **Exact algebraic invariants**:
  - `editable == 0` -> `residual == 0.0` (exact organ/hair/background zero-leakage)
  - `strength == 0` -> `residual == 0.0` (exact zero-slider bypass)
  - Horizontal flip + side channel swap equivariance
  - ONNX hygiene: `Erf = 0`, `BatchNormalization = 0`, `pt_vs_ort_max_abs_diff = 3.05e-05`.

### ONNX Inputs & Outputs (`weights/pm_fold_base_2.onnx`)
| Direction | Name | Shape | Type / Range | Description |
|---|---|---|---|---|
| Input | `rgb` | `[N, 3, 256, 256]` | `float32`, `[0, 255]` | Display-order sRGB lower-face ROI |
| Input | `editable` | `[N, 2, 256, 256]` | `float32`, `{0.0, 1.0}` | Disjoint left/right visible skin masks |
| Input | `strength` | `[N, 2]` | `float32`, `[0.0, 1.0]` | Screen-left and screen-right retouch sliders |
| Output | `image` | `[N, 3, 256, 256]` | `float32`, `[0, 255]` | Retouched sRGB ROI |
| Output | `residual` | `[N, 3, 256, 256]` | `float32` | Exact signed edit `image - rgb` |
| Output | `confidence` | `[N, 2, 256, 256]` | `float32`, `[0, 1]` | Slider-independent fold localization |

---

## End-to-End Reproduction (Dataset Download -> Training -> Inference)

Run all commands from the repository root (`pm-retouch/`):

### 1. Download Public Portrait Datasets
```bash
# List official sources (LaPa, FFHQ, PPR10K, CelebAMask-HQ)
python nasolabial_folds/scripts/download_datasets.py --list

# Show setup instructions for LaPa / FFHQ / PPR10K & create target directories
python nasolabial_folds/scripts/download_datasets.py --dataset lapa --data-dir ./data
python nasolabial_folds/scripts/download_datasets.py --dataset ffhq --data-dir ./data --fetch-metadata
python nasolabial_folds/scripts/download_datasets.py --dataset ppr10k --data-dir ./data

# Verify local downloaded datasets
python nasolabial_folds/scripts/download_datasets.py --verify --data-dir ./data
```

### 2. Build a Group-Disjoint Training Manifest
```bash
python nasolabial_folds/scripts/prepare_index.py \
  --lapa-dir ./data/lapa/LaPa \
  --out ./data/manifest.jsonl
```
*(Optional: add `--lm194-images <dir> --lm194-annos <dir>` for FFHQ / PPR10K 194-point landmarks.)*

### 3. Render the 3D Blender Cycles Shading-Ratio Bank
Requires Blender 5.3+ (`/usr/bin/blender` or `blender` on `PATH`) using the bundled CC0-1.0 sculpted head mesh `nasolabial_folds/assets/portrait.glb`:
```bash
blender --background --factory-startup --disable-autoexec --offline-mode \
  -noaudio --threads 16 \
  --python nasolabial_folds/scripts/render_blender_bank.py -- \
  --out ./data/blender_cycles_bank_v2 --num-rigs 256 --samples 24
```

### 4. Preflight Check & Full Training
```bash
# Verify dataset, pickle safety (<20 MB), zero-slider/zero-mask/DC invariants, Step-0 grads, and ONNX parity
python nasolabial_folds/src/train.py --preflight \
  --variant base_v2 \
  --manifest ./data/manifest.jsonl \
  --bank ./data/blender_cycles_bank_v2 \
  --out-dir ./runs/pm_fold_base_2

# Train PM-Fold/Base/2 in pure FP32
python nasolabial_folds/src/train.py \
  --variant base_v2 \
  --manifest ./data/manifest.jsonl \
  --bank ./data/blender_cycles_bank_v2 \
  --out-dir ./runs/pm_fold_base_2 \
  --epochs 8 --batch-size 4 --workers 4 --max-steps-per-epoch 800 --lr 2.5e-4
```

### 5. Verify Pre-Trained ONNX & Run Inference
```bash
# Check ONNX hygiene, 5-tone DC, zero bypass invariants, and CPU 6T latency
python nasolabial_folds/scripts/benchmark.py \
  --model nasolabial_folds/weights/pm_fold_base_2.onnx

# Run inference on a portrait image
python nasolabial_folds/scripts/infer.py \
  --model nasolabial_folds/weights/pm_fold_base_2.onnx \
  --image ./data/lapa/LaPa/val/images/<id>.jpg \
  --landmarks ./data/lapa/LaPa/val/landmarks/<id>.txt \
  --labels ./data/lapa/LaPa/val/labels/<id>.png \
  --strength 1.0 --out-dir ./outputs
```
