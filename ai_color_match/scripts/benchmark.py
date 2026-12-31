#!/usr/bin/env python3
"""Verify AI Color Match ONNX hygiene, antisymmetric identity invariants, spatial sensitivity & CPU 6T latency."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

PKG_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from ai_color_match.src.arch import render_spatial_color_match  # noqa: E402
from ai_color_match.src.losses import SKIN_RGB_01  # noqa: E402


def _make_two_patch_img(left_rgb: tuple[float, float, float], right_rgb: tuple[float, float, float]) -> np.ndarray:
    img = np.zeros((1, 3, 256, 256), dtype=np.float32)
    for c in range(3):
        img[:, c, :, :128] = left_rgb[c]
        img[:, c, :, 128:] = right_rgb[c]
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(PKG_ROOT / "ai_color_match/weights/ai_color_match.onnx"))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    p = Path(args.model)
    m = onnx.load(str(p))
    ops = [n.op_type for n in m.graph.node]
    erf_count = ops.count("Erf")
    bn_count = ops.count("BatchNormalization")
    in_count = ops.count("InstanceNormalization")
    gn_count = ops.count("GroupNormalization")
    assert erf_count == bn_count == in_count == gn_count == 0, f"Forbidden ops: Erf={erf_count} BN={bn_count} IN={in_count} GN={gn_count}"

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])

    # 1. Five-skin-tone self-reference flat DC check
    flat_dc: dict[str, float] = {}
    for name, rgb_val in zip(("deep", "tan", "warm", "mid", "fair"), SKIN_RGB_01):
        fld = np.broadcast_to(np.array(rgb_val, dtype=np.float32)[None, :, None, None], (1, 3, 256, 256)).copy()
        dl, bg = sess.run(["delta_lut", "bilateral_grid"], {"source": fld, "reference": fld})
        out = render_spatial_color_match(torch.from_numpy(fld), torch.from_numpy(dl), torch.from_numpy(bg)).numpy()
        flat_dc[name] = round(float(np.abs(out - fld).max() * 255.0), 6)
    assert max(flat_dc.values()) <= 0.01, flat_dc

    # 2. Exact F(X, X) == Identity invariant on inhomogeneous images
    rng = np.random.default_rng(42)
    src = rng.uniform(0.0, 1.0, (1, 3, 256, 256)).astype(np.float32)
    ref = rng.uniform(0.0, 1.0, (1, 3, 256, 256)).astype(np.float32)
    id_lut, id_grid = sess.run(["delta_lut", "bilateral_grid"], {"source": src, "reference": src})
    self_ref_max_abs = float(max(np.abs(id_lut).max(), np.abs(id_grid).max()))
    assert self_ref_max_abs == 0.0, f"Self-reference identity violated: {self_ref_max_abs}"

    # 3. Spatial pixel-shuffle & two-patch swap falsification checks
    # Build textured spatially distinct source & reference
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32) / 255.0
    tex_src = np.stack([0.3 + 0.5 * yy, 0.2 + 0.4 * xx, 0.6 - 0.4 * yy], axis=0)[None].astype(np.float32)
    tex_ref = np.stack([0.8 * (xx > 0.5), 0.7 * (yy < 0.5), 0.2 + 0.6 * (xx < 0.5)], axis=0)[None].astype(np.float32)
    shuf_ref = tex_ref.reshape(1, 3, -1)[:, :, rng.permutation(256 * 256)].reshape(1, 3, 256, 256)
    l1, g1 = sess.run(["delta_lut", "bilateral_grid"], {"source": tex_src, "reference": tex_ref})
    l2, g2 = sess.run(["delta_lut", "bilateral_grid"], {"source": tex_src, "reference": shuf_ref})
    shuffle_lut_max_diff = float(np.abs(l1 - l2).max())
    shuffle_grid_max_diff = float(np.abs(g1 - g2).max())

    # Two-patch test: same color histogram in reference, swapped left/right layout over structured two-zone source
    tp_src = _make_two_patch_img((0.45, 0.48, 0.52), (0.82, 0.62, 0.48))
    tp_ref_a = _make_two_patch_img((0.15, 0.55, 0.92), (0.92, 0.68, 0.52))
    tp_ref_b = _make_two_patch_img((0.92, 0.68, 0.52), (0.15, 0.55, 0.92))
    la, ga = sess.run(["delta_lut", "bilateral_grid"], {"source": tp_src, "reference": tp_ref_a})
    lb, gb = sess.run(["delta_lut", "bilateral_grid"], {"source": tp_src, "reference": tp_ref_b})
    out_a = render_spatial_color_match(torch.from_numpy(tp_src), torch.from_numpy(la), torch.from_numpy(ga)).numpy()
    out_b = render_spatial_color_match(torch.from_numpy(tp_src), torch.from_numpy(lb), torch.from_numpy(gb)).numpy()
    two_patch_spatial_diff_u8 = float(np.abs(out_a - out_b).mean() * 255.0)
    assert shuffle_grid_max_diff > 1e-3 and two_patch_spatial_diff_u8 > 0.5, (
        f"Spatial sensitivity too low: shuffle={shuffle_grid_max_diff}, two_patch={two_patch_spatial_diff_u8}"
    )

    # 4. CPU 6-thread latency benchmark
    for _ in range(10):
        sess.run(["delta_lut", "bilateral_grid"], {"source": src, "reference": ref})
    ts = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        sess.run(["delta_lut", "bilateral_grid"], {"source": src, "reference": ref})
        ts.append((time.perf_counter() - t0) * 1000.0)

    print(json.dumps({
        "model": str(p),
        "onnx_mb": round(p.stat().st_size / (1024 * 1024), 3),
        "erf_count": erf_count,
        "bn_count": bn_count,
        "in_count": in_count,
        "gn_count": gn_count,
        "flat_dc_max_u8": max(flat_dc.values()),
        "self_ref_max_abs": self_ref_max_abs,
        "shuffle_lut_max_diff": round(shuffle_lut_max_diff, 6),
        "shuffle_grid_max_diff": round(shuffle_grid_max_diff, 6),
        "two_patch_spatial_diff_u8": round(two_patch_spatial_diff_u8, 3),
        "cpu_threads": args.threads,
        "p50_ms": round(float(np.percentile(ts, 50)), 3),
        "p95_ms": round(float(np.percentile(ts, 95)), 3),
    }, indent=2))


if __name__ == "__main__":
    main()
