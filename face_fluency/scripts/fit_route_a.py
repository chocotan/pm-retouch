#!/usr/bin/env python3
"""Fit the Route-A pose-bucketed Hu (ESWA 2021) local contour manifold strictly on `split == 'train'`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from face_fluency.src.geometry import align_matrix_for_lm194, load_template_194, transform_points
from face_fluency.src.route_a import RouteAConfig, RouteAManifold


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool-dir", type=Path, required=True, help="Directory containing meta.jsonl, lm194.npy, contour_v3.npy, valid_v3.npy")
    ap.add_argument("--template", type=Path, default=REPO_ROOT / "face_fluency/weights/face_fluency_flow.template.bin")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg = RouteAConfig()
    tpl194 = load_template_194(args.template)
    lm_mmap = np.load(args.pool_dir / "lm194.npy", mmap_mode="r")
    contour_v3 = np.load(args.pool_dir / "contour_v3.npy", mmap_mode="r")
    valid_v3 = np.load(args.pool_dir / "valid_v3.npy")

    rows = [
        json.loads(line)
        for line in (args.pool_dir / "meta.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tr_ids = np.array(
        [int(r["idx"]) for r in rows if r["split"] == "train" and 0 <= int(r["idx"]) < len(valid_v3) and bool(valid_v3[int(r["idx"])])],
        dtype=np.int64,
    )
    print(f"[fit_route_a] Aligning {len(tr_ids)} train-split faces...", flush=True)
    lm_tr = np.empty((len(tr_ids), 194, 2), dtype=np.float64)
    for k, pidx in enumerate(tr_ids):
        lms = np.array(lm_mmap[int(pidx)], dtype=np.float32)
        m, _ = align_matrix_for_lm194(lms, tpl194)
        lm_tr[k] = transform_points(lms, m)

    c_tr = np.asarray(contour_v3[tr_ids], dtype=np.float64)
    manifold = RouteAManifold.fit_from_train_pool(
        lm_tr,
        c_tr[:, 0, :, 0:2], c_tr[:, 0, :, 2:4], c_tr[:, 0, :, 4],
        c_tr[:, 1, :, 0:2], c_tr[:, 1, :, 2:4], c_tr[:, 1, :, 4],
        cfg=cfg,
    )
    out_path = args.out or (args.pool_dir / "route_a_manifold.npz")
    manifold.save(out_path)
    print(
        f"[fit_route_a] Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KiB, "
        f"n_refs={len(manifold.ref_pose)}) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
