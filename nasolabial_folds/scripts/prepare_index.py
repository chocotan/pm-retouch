#!/usr/bin/env python3
"""Scan downloaded portrait datasets and build a group-disjoint JSONL training manifest.

Supports:
  - LaPa (`{train,val}/{images,labels,landmarks}` with 106-pt landmarks & 11-class labels)
  - MediaPipe 468/478-pt landmark folders (`--mp478-images` + `--mp478-annos`, e.g. FFHQ / PPR10K via `extract_landmarks.py`)
  - Custom 194-pt landmark portrait folders (`--lm194-images` + `--lm194-annos`)

Deduplicates by SHA-256 and enforces zero overlap across train/val by Flickr parent ID / shoot ID.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


LAPA_RE = re.compile(r'(?:(?:HELEN|AFW)_)?(\d+)_\d+(?:_\d+)?\.jpg', re.IGNORECASE)
PPR_RE = re.compile(r'(\d+)_\d+')
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}


def _sha256_file(path: Path) -> str:
    h = sha256()
    with path.open('rb') as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _group_key(dataset: str, path: Path) -> str:
    if dataset == 'lapa':
        m = LAPA_RE.fullmatch(path.name)
        if m:
            return f'flickr:{int(m.group(1))}'
    if dataset == 'ppr10k':
        m = PPR_RE.fullmatch(path.stem)
        if m:
            return f'shoot:{int(m.group(1))}'
    return f'{dataset}:{path.stem}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lapa-dir', default=None, help='Path to extracted LaPa root (containing train/ and val/)')
    parser.add_argument('--mp478-images', action='append', default=[], help='Folder of portrait images paired with MediaPipe 478-pt .npy/.json landmarks')
    parser.add_argument('--mp478-annos', action='append', default=[], help='Matching folder of <stem>.npy or <stem>.json MediaPipe 478-pt landmarks')
    parser.add_argument('--mp478-weight', type=float, default=2.0, help='Sampling weight for MediaPipe 478-pt HD folders')
    parser.add_argument('--lm194-images', action='append', default=[], help='Extra folder of portrait images with matching 194-pt .npy/.json landmarks')
    parser.add_argument('--lm194-annos', action='append', default=[], help='Matching folder of <stem>.npy or <stem>.json 194-pt landmarks')
    parser.add_argument('--lm194-weight', type=float, default=2.0, help='Sampling weight for extra HD 194-pt folders')
    parser.add_argument('--out', required=True, help='Output JSONL manifest path')
    parser.add_argument('--max-per-split', type=int, default=0, help='Optional cap per split (0 = all)')
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_sha: set[str] = set()
    train_groups: set[str] = set()
    records: list[dict] = []

    if args.lapa_dir:
        lapa_root = Path(args.lapa_dir)
        for split in ('train', 'val'):
            img_dir = lapa_root / split / 'images'
            lbl_dir = lapa_root / split / 'labels'
            lmk_dir = lapa_root / split / 'landmarks'
            if not img_dir.is_dir():
                continue
            added = 0
            for img_p in sorted(img_dir.iterdir()):
                if not img_p.is_file() or img_p.suffix.lower() not in IMG_EXTS:
                    continue
                lbl_p = lbl_dir / f'{img_p.stem}.png'
                lmk_p = lmk_dir / f'{img_p.stem}.txt'
                if not lbl_p.is_file() or not lmk_p.is_file():
                    continue
                digest = _sha256_file(img_p)
                if digest in seen_sha:
                    continue
                gk = _group_key('lapa', img_p)
                if split == 'val' and gk in train_groups:
                    continue
                seen_sha.add(digest)
                if split == 'train':
                    train_groups.add(gk)
                records.append({
                    'id': f'lapa:{img_p.stem}',
                    'dataset': 'lapa',
                    'split': split,
                    'group_id': gk,
                    'sha256': digest,
                    'landmark_type': 'lapa106',
                    'image': str(img_p.resolve()),
                    'label': str(lbl_p.resolve()),
                    'landmarks': str(lmk_p.resolve()),
                    'weight': 1.0,
                })
                added += 1
                if args.max_per_split > 0 and added >= args.max_per_split:
                    break

    if len(args.mp478_images) != len(args.mp478_annos):
        raise SystemExit('--mp478-images and --mp478-annos must be paired 1:1')
    if len(args.lm194_images) != len(args.lm194_annos):
        raise SystemExit('--lm194-images and --lm194-annos must be paired 1:1')

    extra_sources = [
        ('mp478', float(args.mp478_weight), args.mp478_images, args.mp478_annos),
        ('lm194', float(args.lm194_weight), args.lm194_images, args.lm194_annos),
    ]
    for kind, src_weight, img_dirs, anno_dirs in extra_sources:
        for idx_src, (img_dir_s, anno_dir_s) in enumerate(zip(img_dirs, anno_dirs)):
            img_dir = Path(img_dir_s)
            anno_dir = Path(anno_dir_s)
            added = 0
            for img_p in sorted(img_dir.rglob('*')):
                if not img_p.is_file() or img_p.suffix.lower() not in IMG_EXTS:
                    continue
                cand_npy = anno_dir / f'{img_p.stem}.npy'
                cand_json = anno_dir / f'{img_p.stem}.json'
                lmk_p = cand_npy if cand_npy.is_file() else (cand_json if cand_json.is_file() else None)
                if lmk_p is None:
                    continue
                digest = _sha256_file(img_p)
                if digest in seen_sha:
                    continue
                seen_sha.add(digest)
                gk = _group_key(f'{kind}_{idx_src}', img_p)
                split = 'val' if (int(digest[:8], 16) % 10 == 0 and gk not in train_groups) else 'train'
                if split == 'train':
                    train_groups.add(gk)
                records.append({
                    'id': f'{kind}:{img_p.stem}',
                    'dataset': f'{kind}_{idx_src}',
                    'split': split,
                    'group_id': gk,
                    'sha256': digest,
                    'landmark_type': kind,
                    'image': str(img_p.resolve()),
                    'label': None,
                    'landmarks': str(lmk_p.resolve()),
                    'weight': src_weight,
                })
                added += 1
                if args.max_per_split > 0 and added >= args.max_per_split:
                    break

    with out_path.open('w', encoding='utf-8') as f:
        for rec in records:
            f.write(json.dumps(rec) + '\n')

    n_train = sum(1 for r in records if r['split'] == 'train')
    n_val = sum(1 for r in records if r['split'] == 'val')
    print(json.dumps({'manifest': str(out_path), 'total': len(records), 'train': n_train, 'val': n_val}))


if __name__ == '__main__':
    main()
