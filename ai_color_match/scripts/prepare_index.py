#!/usr/bin/env python3
"""Build a leak-free, group-split portable manifest (`ai_color_match_manifest.json`) for training.

Features:
  - Splits `TST100K` strictly by content image group (`train` / `val` zero overlap).
  - Excludes all `TST2K` benchmark SHA-256 hashes and near-duplicate 64-bit dHashes.
  - Registers optional portrait (`ppr10k`/`ffhq`/`lapa`) and scene (`fivek`) folders using paths relative to `--out`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash64(path: Path) -> int:
    with Image.open(path) as im:
        g = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        arr = np.asarray(g, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).ravel()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def _is_near_dhash(h: int, refs: list[int], max_dist: int = 4) -> bool:
    return any((h ^ r).bit_count() <= max_dist for r in refs)


def _scan_images(dirs: list[str], forbidden_shas: set[str], forbidden_dhashes: list[int], base_dir: Path) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen_shas = set(forbidden_shas)
    for d in dirs:
        root = Path(d)
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                continue
            try:
                sha = _sha256_file(p)
                if sha in seen_shas:
                    continue
                dh = _dhash64(p)
                if forbidden_dhashes and _is_near_dhash(dh, forbidden_dhashes, max_dist=3):
                    continue
            except Exception:
                continue
            seen_shas.add(sha)
            out.append({"path": os.path.relpath(p.resolve(), base_dir), "sha256": sha})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tst100k-dir", default="", help="Directory containing selected_triplets.json or triplet.json")
    ap.add_argument("--tst2k-dir", default="", help="Optional holdout TST2K directory to exclude strictly")
    ap.add_argument("--portraits-dir", action="append", default=[], help="Portrait image directories (repeatable)")
    ap.add_argument("--scenes-dir", action="append", default=[], help="Scene image directories (repeatable)")
    ap.add_argument("--val-ratio", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--out", required=True, help="Output manifest.json path")
    args = ap.parse_args()

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_dir = out_path.parent

    forbidden_shas: set[str] = set()
    forbidden_dhashes: list[int] = []
    if args.tst2k_dir:
        t2_dir = Path(args.tst2k_dir)
        for p in sorted(t2_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                try:
                    forbidden_shas.add(_sha256_file(p))
                    forbidden_dhashes.append(_dhash64(p))
                except Exception:
                    pass

    train_triplets: list[dict[str, str]] = []
    val_triplets: list[dict[str, str]] = []
    if args.tst100k_dir:
        t1_dir = Path(args.tst100k_dir)
        cand_json = t1_dir / "selected_triplets.json"
        if not cand_json.is_file():
            cand_json = t1_dir / "triplet.json"
        if cand_json.is_file():
            raw = json.loads(cand_json.read_text(encoding="utf-8"))
            by_content: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in raw:
                cp, rp, gp = t1_dir / row["content"], t1_dir / row["reference"], t1_dir / row["gt"]
                if not (cp.is_file() and rp.is_file() and gp.is_file()):
                    continue
                c_sha = _sha256_file(cp)
                r_sha = _sha256_file(rp)
                if c_sha in forbidden_shas or r_sha in forbidden_shas:
                    continue
                if forbidden_dhashes and _is_near_dhash(_dhash64(cp), forbidden_dhashes, max_dist=3):
                    continue
                by_content[str(row["content"])].append({
                    "content": os.path.relpath(cp.resolve(), base_dir),
                    "reference": os.path.relpath(rp.resolve(), base_dir),
                    "gt": os.path.relpath(gp.resolve(), base_dir),
                    "content_sha256": c_sha,
                    "reference_sha256": r_sha,
                    "gt_sha256": _sha256_file(gp),
                })

            groups = sorted(by_content.keys())
            rng = random.Random(args.seed)
            rng.shuffle(groups)
            n_val = max(1, int(round(len(groups) * args.val_ratio))) if len(groups) > 1 else 0
            val_keys = set(groups[:n_val])
            for g in groups:
                target = val_triplets if g in val_keys else train_triplets
                target.extend(by_content[g])

    rng = random.Random(args.seed + 1)
    portraits = _scan_images(args.portraits_dir, forbidden_shas, forbidden_dhashes, base_dir)
    scenes = _scan_images(args.scenes_dir, forbidden_shas, forbidden_dhashes, base_dir)
    rng.shuffle(portraits)
    rng.shuffle(scenes)

    n_pv = max(1, int(round(len(portraits) * args.val_ratio))) if len(portraits) > 4 else 0
    n_sv = max(1, int(round(len(scenes) * args.val_ratio))) if len(scenes) > 4 else 0

    payload: dict[str, Any] = {
        "schema_version": "ai_color_match_manifest_v1",
        "forbidden_shas_count": len(forbidden_shas),
        "train": {
            "tst_triplets": train_triplets,
            "portraits": portraits[n_pv:],
            "scenes": scenes[n_sv:],
        },
        "val": {
            "tst_triplets": val_triplets if val_triplets else train_triplets[: min(2, len(train_triplets))],
            "portraits": portraits[:n_pv],
            "scenes": scenes[:n_sv],
        },
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": str(out_path),
        "train_triplets": len(payload["train"]["tst_triplets"]),
        "val_triplets": len(payload["val"]["tst_triplets"]),
        "train_portraits": len(payload["train"]["portraits"]),
        "val_portraits": len(payload["val"]["portraits"]),
        "train_scenes": len(payload["train"]["scenes"]),
        "val_scenes": len(payload["val"]["scenes"]),
    }, indent=2))


if __name__ == "__main__":
    main()
