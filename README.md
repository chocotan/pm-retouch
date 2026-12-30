# PM-Retouch

Autonomous, lightweight, texture-preserving portrait retouching models and physics-based 3D Cycles training pipelines built in-house from scratch.

---

## Model Registry

| Feature / Task | Subdirectory | Architecture | Size (FP32 ONNX) | CPU 6T Latency | Status |
|---|---|---|---:|---:|---|
| **Nasolabial Folds (法令纹)** | [`nasolabial_folds/`](nasolabial_folds/) | `PM-Fold/Base/2` (`2.93M` params, `256×256` ROI) | `11.21 MB` | `p50 12.9 ms` / `p95 18.0 ms` | Released |

---

## Highlights

- **Physics-based 3D illumination modeling**: Combines high-resolution public portrait datasets (`LaPa`, `FFHQ`, `PPR10K`) with a **Blender 5.3+ Cycles** linear-irradiance 3D shading-ratio bank (`256` multi-morph lighting rigs) in linear sRGB space, preserving skin pores, whiskers, and facial hair without plastic blurring.
- **Strict algebraic safety invariants**: Zero bias in the contrast path guarantees exact zero DC shift across skin tones (`flat_dc = 0.0`), zero output when `strength = 0` or `editable = 0`, exact left-right reflection equivariance, and `0.00 u8` leakage outside editable skin.
- **Deploy-friendly ONNX**: Pure FP32 (`Erf = 0`, `BatchNormalization = 0`), running under `18 ms` p95 on 6 CPU threads.
- **End-to-end reproducible pipeline**: Each model subdirectory is self-contained with dataset acquisition guides, manifest indexing, Blender 3D synthetic bank rendering, PyTorch training, ONNX verification/benchmarking, and inference scripts.

---

## Quickstart (`nasolabial_folds`)

See [`nasolabial_folds/README.md`](nasolabial_folds/README.md) for the full documentation, visual showcase on public portraits, and end-to-end commands:

```bash
pip install -e .

# Verify pre-trained ONNX invariants & CPU speed
python nasolabial_folds/scripts/benchmark.py \
  --model nasolabial_folds/weights/pm_fold_base_2.onnx

# Dataset acquisition guide & local verification
python nasolabial_folds/scripts/download_datasets.py --list
```
