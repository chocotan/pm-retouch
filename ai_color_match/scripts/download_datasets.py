#!/usr/bin/env python3
"""Dataset & teacher acquisition helper for `ai_color_match`.

Usage:
  python ai_color_match/scripts/download_datasets.py --list
  python ai_color_match/scripts/download_datasets.py --verify --data-dir ./data
  python ai_color_match/scripts/download_datasets.py --dataset tst2k --data-dir ./data
  python ai_color_match/scripts/download_datasets.py --dataset tst100k --data-dir ./data
  python ai_color_match/scripts/download_datasets.py --dataset petal --data-dir ./data
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
from typing import Any

import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


DATASETS: dict[str, dict[str, Any]] = {
    "tst100k": {
        "name": "ToneStyle/TST100K (Lightroom-preset tone/color triplets, train source)",
        "local_subdir": "tst100k",
        "source_url": "https://huggingface.co/datasets/ToneStyle/TST100K",
        "layout": "triplet.json + {images/*.jpg,png}",
        "notes": "Auto-downloadable subset via huggingface_hub (`--dataset tst100k`).",
    },
    "tst2k": {
        "name": "ToneStyle/TST2K (Unseen Lightroom-preset benchmark triplets)",
        "local_subdir": "tst2k",
        "source_url": "https://huggingface.co/datasets/ToneStyle/TST2K",
        "layout": "<id>/{content.png, reference.png, gt.png}",
        "notes": "Auto-downloadable clean holdout benchmark (`--dataset tst2k`).",
    },
    "petal": {
        "name": "JiacongFang/PETAL (Photographic Style Encoder + LUT Teacher)",
        "local_subdir": "petal",
        "source_url": "https://github.com/jiacongfang/PETAL",
        "layout": "repo/ (cloned from GitHub) + ckpts/{style_encoder.pt, lut_model.pt}",
        "notes": "Clones official repo; follow PETAL README links to download `style_encoder.pt` & `lut_model.pt` into `ckpts/`.",
    },
    "ppr10k": {
        "name": "PPR10K (Portrait Photo Retouching 10K, HD/4K portraits)",
        "local_subdir": "ppr10k/source",
        "source_url": "https://github.com/csjliang/PPR10K",
        "layout": "<group>_<idx>.jpg|.png",
        "notes": "Download original unretouched portraits from the official PPR10K repository.",
    },
    "ffhq": {
        "name": "FFHQ (Flickr-Faces-HQ, 70,000 portraits)",
        "local_subdir": "ffhq/images1024x1024",
        "source_url": "https://github.com/NVlabs/ffhq-dataset",
        "layout": "00000.png ~ 69999.png",
        "notes": "Optional high-resolution portrait pool via official NVlabs downloader.",
    },
    "lapa": {
        "name": "LaPa (22,168 portraits)",
        "local_subdir": "lapa/LaPa",
        "source_url": "https://github.com/JDAI-CV/lapa-dataset",
        "layout": "{train,val,test}/images/*.jpg",
        "notes": "Optional diverse lighting/angle portrait corpus.",
    },
    "fivek": {
        "name": "MIT-Adobe FiveK (5,000 RAW/sRGB scene photographs)",
        "local_subdir": "fivek",
        "source_url": "https://data.csail.mit.edu/graphics/fivek/",
        "layout": "expert_c/*.jpg or processed RGB scenes",
        "notes": "Recommended scene corpus for foliage/sky/architectural pairing.",
    },
}


def _count_images(path: Path) -> int:
    if not path.is_dir():
        return 0
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
    return sum(1 for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts)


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


def cmd_list() -> None:
    print(f"{'Dataset ID':<14} {'Default Subdir':<28} {'Official Source'}")
    print("-" * 92)
    for k, spec in DATASETS.items():
        print(f"{k:<14} {spec['local_subdir']:<28} {spec['source_url']}")
        print(f"  Layout: {spec['layout']}")
        print(f"  Notes : {spec['notes']}\n")


def cmd_verify(data_dir: Path) -> None:
    print(f"{'Dataset ID':<14} {'Status':<10} {'Files':>8}  {'Path'}")
    print("-" * 92)
    for k, spec in DATASETS.items():
        p = data_dir / spec["local_subdir"]
        if k == "petal":
            has_repo = (p / "repo").is_dir()
            has_ckpt = (p / "ckpts" / "style_encoder.pt").is_file() and (p / "ckpts" / "lut_model.pt").is_file()
            n = int(has_repo) + 2 * int(has_ckpt)
            status = "OK" if (has_repo and has_ckpt) else ("PARTIAL" if has_repo else "MISSING")
        else:
            n = _count_images(p)
            status = "OK" if n > 0 else "MISSING"
        print(f"{k:<14} {status:<10} {n:>8}  {p}")


def _download_hf_file(repo_id: str, rel_path: str, dst_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    return Path(hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type="dataset", local_dir=str(dst_dir)))


def _download_tst2k(data_dir: Path, count: int) -> None:
    from huggingface_hub import HfApi  # noqa: PLC0415

    out_dir = data_dir / DATASETS["tst2k"]["local_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = sorted(api.list_repo_files("ToneStyle/TST2K", repo_type="dataset"))
    groups = defaultdict(set)
    for fp in files:
        parts = fp.split("/")
        if len(parts) == 2 and parts[0].isdigit() and parts[1] in ("content.png", "reference.png", "gt.png"):
            groups[int(parts[0])].add(parts[1])
    complete_ids = sorted(i for i, roles in groups.items() if len(roles) == 3)
    step = max(1, len(complete_ids) // max(1, count))
    selected = complete_ids[::step][:count]

    tasks = [f"{fid:04d}/{role}" for fid in selected for role in ("content.png", "reference.png", "gt.png")]
    print(f"[tst2k] downloading {len(tasks)} files ({len(selected)} triplets) -> {out_dir}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_download_hf_file, "ToneStyle/TST2K", rp, out_dir) for rp in tasks]
        for fut in as_completed(futs):
            fut.result()

    items = []
    for fid in selected:
        s = f"{fid:04d}"
        items.append({
            "id": s,
            "content": f"{s}/content.png",
            "reference": f"{s}/reference.png",
            "gt": f"{s}/gt.png",
            "content_sha256": _sha256_file(out_dir / s / "content.png"),
            "reference_sha256": _sha256_file(out_dir / s / "reference.png"),
            "gt_sha256": _sha256_file(out_dir / s / "gt.png"),
            "content_dhash": _dhash64(out_dir / s / "content.png"),
        })
    (out_dir / "manifest.json").write_text(json.dumps({"repo": "ToneStyle/TST2K", "count": len(items), "items": items}, indent=2) + "\n", encoding="utf-8")
    print(f"[tst2k] wrote manifest ({len(items)} triplets)")


def _download_tst100k(data_dir: Path, train_contents: int, val_contents: int, triplets_per_content: int) -> None:
    out_dir = data_dir / DATASETS["tst100k"]["local_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tst2k_dir = data_dir / DATASETS["tst2k"]["local_subdir"]
    if not (tst2k_dir / "manifest.json").is_file():
        _download_tst2k(data_dir, 100)

    tst2k = json.loads((tst2k_dir / "manifest.json").read_text(encoding="utf-8"))
    forbidden_shas = {it[k] for it in tst2k["items"] for k in ("content_sha256", "reference_sha256", "gt_sha256")}

    triplet_path = _download_hf_file("ToneStyle/TST100K", "triplet.json", out_dir)
    triplets = json.loads(Path(triplet_path).read_text(encoding="utf-8"))
    by_content: dict[str, list[dict[str, str]]] = defaultdict(list)
    for t in triplets:
        by_content[str(t["content"])].append(t)

    rng = random.Random(20261230)
    candidates = sorted(c for c, lst in by_content.items() if len(lst) >= triplets_per_content)
    rng.shuffle(candidates)
    chosen = candidates[: train_contents + val_contents]

    files_to_fetch: set[str] = set()
    kept_groups: list[list[dict[str, str]]] = []
    for c in chosen:
        lst = list(by_content[c])
        rng.shuffle(lst)
        pick = lst[:triplets_per_content]
        kept_groups.append(pick)
        for t in pick:
            files_to_fetch.update([t["content"], t["reference"], t["gt"]])

    print(f"[tst100k] downloading {len(files_to_fetch)} files for {len(kept_groups)} content groups -> {out_dir}")
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(_download_hf_file, "ToneStyle/TST100K", rp, out_dir) for rp in sorted(files_to_fetch)]
        for fut in as_completed(futs):
            fut.result()

    # Save filtered triplet list excluding exact TST2K SHAs
    filtered = []
    for grp in kept_groups:
        for t in grp:
            if any(_sha256_file(out_dir / t[k]) in forbidden_shas for k in ("content", "reference", "gt")):
                continue
            filtered.append(t)
    (out_dir / "selected_triplets.json").write_text(json.dumps(filtered, indent=2) + "\n", encoding="utf-8")
    print(f"[tst100k] saved {len(filtered)} clean triplets -> {out_dir / 'selected_triplets.json'}")


def _setup_petal(data_dir: Path) -> None:
    petal_dir = data_dir / DATASETS["petal"]["local_subdir"]
    repo_dir = petal_dir / "repo"
    ckpts_dir = petal_dir / "ckpts"
    ckpts_dir.mkdir(parents=True, exist_ok=True)
    if not repo_dir.is_dir():
        print(f"[petal] cloning https://github.com/jiacongfang/PETAL.git -> {repo_dir}")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/jiacongfang/PETAL.git", str(repo_dir)], check=True)
    print(f"[petal] repo ready at {repo_dir}")
    print(f"  Place `style_encoder.pt` & `lut_model.pt` from PETAL release into: {ckpts_dir}")


def cmd_download(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    if args.dataset == "tst2k":
        _download_tst2k(data_dir, args.tst2k_count)
    elif args.dataset == "tst100k":
        _download_tst100k(data_dir, args.train_contents, args.val_contents, args.triplets_per_content)
    elif args.dataset == "petal":
        _setup_petal(data_dir)
    else:
        spec = DATASETS[args.dataset]
        dst = data_dir / spec["local_subdir"]
        dst.mkdir(parents=True, exist_ok=True)
        print(f"[dataset] {spec['name']}")
        print(f"  Target dir : {dst}")
        print(f"  Layout     : {spec['layout']}")
        print(f"  Official   : {spec['source_url']}")
        print(f"  Guide      : {spec['notes']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="List supported datasets and official URLs")
    ap.add_argument("--verify", action="store_true", help="Verify local datasets and PETAL checkpoints under --data-dir")
    ap.add_argument("--dataset", choices=tuple(DATASETS.keys()), help="Download or prepare target directory for a dataset")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--tst2k-count", type=int, default=100)
    ap.add_argument("--train-contents", type=int, default=1200)
    ap.add_argument("--val-contents", type=int, default=100)
    ap.add_argument("--triplets-per-content", type=int, default=2)
    args = ap.parse_args()

    if args.verify:
        cmd_verify(Path(args.data_dir))
    elif args.dataset:
        cmd_download(args)
    else:
        cmd_list()


if __name__ == "__main__":
    main()
