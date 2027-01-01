#!/usr/bin/env python3
"""ONNX contract, hygiene, zero-mask invariant, and CPU 6-thread latency benchmark for `face_fluency`."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from face_fluency.src.geometry import jacobian_min_and_folds


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        type=Path,
        default=REPO_ROOT / "face_fluency/weights/face_fluency_flow_20270102.onnx",
    )
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args()

    model_path = args.model.resolve()
    m = onnx.load(str(model_path))
    ops: dict[str, int] = {}
    for node in m.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(42)
    x_rand = rng.uniform(-1.0, 1.0, size=(1, 4, 512, 512)).astype(np.float32)
    x_rand[:, 3] = rng.uniform(0.0, 1.0, size=(1, 512, 512)).astype(np.float32)

    x_zero = x_rand.copy()
    x_zero[:, 3] = 0.0
    out_zero = sess.run(None, {inp_name: x_zero})[0][0]
    zero_max_px = float(np.hypot(out_zero[0], out_zero[1]).max() * 256.0)

    out_rand = sess.run(None, {inp_name: x_rand})[0][0]
    min_j, folds = jacobian_min_and_folds(out_rand)

    for _ in range(5):
        sess.run(None, {inp_name: x_rand})
    times_ms = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x_rand})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    rep = {
        "model": str(model_path),
        "bytes": model_path.stat().st_size,
        "mib": round(model_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(model_path),
        "erf_count": ops.get("Erf", 0),
        "bn_count": ops.get("BatchNormalization", 0),
        "in_count": ops.get("InstanceNormalization", 0),
        "gn_count": ops.get("GroupNormalization", 0),
        "zero_mask_max_px512": zero_max_px,
        "rand_min_det_j": round(min_j, 4),
        "rand_fold_px": int(folds),
        "cpu_bench": {
            "threads": args.threads,
            "runs": args.runs,
            "p50_ms": round(float(np.median(times_ms)), 2),
            "p95_ms": round(float(np.percentile(times_ms, 95.0)), 2),
            "min_ms": round(float(min(times_ms)), 2),
        },
    }
    print(json.dumps(rep, indent=2))
    assert rep["erf_count"] == 0 and rep["bn_count"] == 0 and rep["in_count"] == 0 and rep["gn_count"] == 0
    assert rep["zero_mask_max_px512"] == 0.0
    assert rep["rand_fold_px"] == 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
