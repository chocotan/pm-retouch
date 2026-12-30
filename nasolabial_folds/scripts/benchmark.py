#!/usr/bin/env python3
"""Verify PM-Fold ONNX hygiene, algebraic invariants, and CPU 6-thread latency."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort

PKG_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from nasolabial_folds.src.losses import SKIN_RGB


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=str(PKG_ROOT / 'nasolabial_folds/weights/pm_fold_base_2.onnx'))
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--iters', type=int, default=100)
    args = parser.parse_args()

    p = Path(args.model)
    m = onnx.load(str(p))
    ops = [n.op_type for n in m.graph.node]
    erf_count = ops.count('Erf')
    bn_count = ops.count('BatchNormalization')
    assert erf_count == 0 and bn_count == 0, f'Disallowed ops: Erf={erf_count}, BN={bn_count}'

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(p), sess_options=so, providers=['CPUExecutionProvider'])

    ed = np.zeros((1, 2, 256, 256), dtype=np.float32)
    ed[0, 0, :, :128] = 1.0
    ed[0, 1, :, 128:] = 1.0
    ones = np.ones((1, 2), dtype=np.float32)
    zeros = np.zeros((1, 2), dtype=np.float32)

    flat_dc = {}
    for name, rgb_val in zip(('deep', 'tan', 'warm', 'mid', 'fair'), SKIN_RGB):
        fld = np.broadcast_to(np.array(rgb_val, dtype=np.float32)[None, :, None, None], (1, 3, 256, 256)).copy()
        res = sess.run(['residual'], {'rgb': fld, 'editable': ed, 'strength': ones})[0][0]
        flat_dc[name] = round(max(float(np.abs(res[:, :, :128].mean((1, 2))).max()),
                                  float(np.abs(res[:, :, 128:].mean((1, 2))).max())), 6)
    assert max(flat_dc.values()) <= 0.10, flat_dc

    rng = np.random.Generator(np.random.PCG64(42))
    rgb = rng.uniform(0, 255, (1, 3, 256, 256)).astype(np.float32)
    zs = float(np.abs(sess.run(['residual'], {'rgb': rgb, 'editable': ed, 'strength': zeros})[0]).max())
    zm = float(np.abs(sess.run(['residual'], {'rgb': rgb, 'editable': np.zeros_like(ed), 'strength': ones})[0]).max())
    assert zs == 0.0 and zm == 0.0

    for _ in range(10):
        sess.run(['image'], {'rgb': rgb, 'editable': ed, 'strength': ones})
    ts = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        sess.run(['image'], {'rgb': rgb, 'editable': ed, 'strength': ones})
        ts.append((time.perf_counter() - t0) * 1000.0)

    print(json.dumps({
        'model': str(p),
        'onnx_mb': round(p.stat().st_size / (1024 * 1024), 3),
        'erf_count': erf_count,
        'bn_count': bn_count,
        'flat_dc_max_u8': max(flat_dc.values()),
        'zero_slider_max_abs': zs,
        'zero_mask_max_abs': zm,
        'cpu_threads': args.threads,
        'p50_ms': round(float(np.percentile(ts, 50)), 3),
        'p95_ms': round(float(np.percentile(ts, 95)), 3),
    }, indent=2))


if __name__ == '__main__':
    main()
