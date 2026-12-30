#!/usr/bin/env python3
"""Dataset acquisition helper & local inventory checker for PM-Fold (`nasolabial_folds`).

Usage:
  python nasolabial_folds/scripts/download_datasets.py --list
  python nasolabial_folds/scripts/download_datasets.py --verify --data-dir ./data
  python nasolabial_folds/scripts/download_datasets.py --dataset lapa --data-dir ./data
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve


DATASETS: dict[str, dict[str, Any]] = {
    'lapa': {
        'name': 'LaPa (Landmark-Guided Face Parsing, 22,168 portraits + 106-pt landmarks + 11-class labels)',
        'local_subdir': 'lapa/LaPa',
        'source_url': 'https://github.com/JDAI-CV/lapa-dataset',
        'direct_urls': {},
        'structure': '{train,val,test}/{images/*.jpg, labels/*.png, landmarks/*.txt}',
        'weight': 1.0,
        'notes': (
            'Clone/check the official LaPa repository for Google Drive / Baidu Pan archive links '
            '(LaPa.tar.gz) and extract into <data_dir>/lapa/LaPa/.'
        ),
    },
    'ffhq': {
        'name': 'FFHQ (Flickr-Faces-HQ, 70,000 aligned 1024x1024 portraits)',
        'local_subdir': 'ffhq/images1024x1024',
        'source_url': 'https://github.com/NVlabs/ffhq-dataset',
        'direct_urls': {
            'ffhq-dataset-v2.json': 'https://raw.githubusercontent.com/NVlabs/ffhq-dataset/master/ffhq-dataset-v2.json',
        },
        'structure': 'images1024x1024/00000.png ~ 69999.png (plus 194-pt landmark JSON/NPY)',
        'weight': 1.5,
        'notes': (
            'Official repository provides `download_ffhq.py` and Google Drive mirror instructions '
            '(`python download_ffhq.py --images`).'
        ),
    },
    'ppr10k': {
        'name': 'PPR10K (Portrait Photo Retouching 10K, 4K/HD human portraits)',
        'local_subdir': 'ppr10k/source',
        'source_url': 'https://github.com/csjliang/PPR10K',
        'direct_urls': {},
        'structure': '<group>_<index>.jpg or .png (plus 194-pt landmark JSON/NPY)',
        'weight': 3.0,
        'notes': (
            'Download original unretouched `source` portraits from the official PPR10K links '
            'and place under <data_dir>/ppr10k/source/.'
        ),
    },
    'celebamask-hq': {
        'name': 'CelebAMask-HQ (30,000 HD faces + 19 semantic classes)',
        'local_subdir': 'celebamask-hq/CelebAMask-HQ',
        'source_url': 'https://github.com/switchablenorms/CelebAMask-HQ',
        'direct_urls': {},
        'structure': 'CelebA-HQ-img/{0..29999}.jpg and CelebAMask-HQ-mask-anno/',
        'weight': 1.0,
        'notes': 'Optional extra portrait corpus; follow official CelebAMask-HQ release links.',
    },
}


def count_images(path: Path) -> int:
    if not path.is_dir():
        return 0
    exts = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp'}
    return sum(1 for p in path.rglob('*') if p.is_file() and p.suffix.lower() in exts)


def cmd_list() -> None:
    print(f"{'Dataset ID':<16} {'Default Subdir':<32} {'Official Source'}")
    print('-' * 96)
    for k, spec in DATASETS.items():
        print(f"{k:<16} {spec['local_subdir']:<32} {spec['source_url']}")
        print(f"  Layout: {spec['structure']}")
        print(f"  Notes : {spec['notes']}\n")


def cmd_verify(data_dir: Path) -> None:
    print(f"{'Dataset ID':<16} {'Status':<10} {'Images':>8}  {'Path'}")
    print('-' * 96)
    for k, spec in DATASETS.items():
        p = data_dir / spec['local_subdir']
        n = count_images(p)
        status = 'OK' if n > 0 else 'MISSING'
        print(f"{k:<16} {status:<10} {n:>8}  {p}")


def cmd_download(dataset_id: str, data_dir: Path, fetch_metadata: bool) -> None:
    if dataset_id not in DATASETS:
        raise SystemExit(f"Unknown dataset '{dataset_id}'. Choices: {', '.join(DATASETS)}")
    spec = DATASETS[dataset_id]
    dst = data_dir / spec['local_subdir']
    dst.mkdir(parents=True, exist_ok=True)
    print(f"[dataset] {spec['name']}")
    print(f"  Target dir : {dst}")
    print(f"  Layout     : {spec['structure']}")
    print(f"  Official   : {spec['source_url']}")
    print(f"  Guide      : {spec['notes']}")

    if fetch_metadata and spec['direct_urls']:
        for fname, url in spec['direct_urls'].items():
            out_file = dst.parent / fname
            print(f"[fetch] {url} -> {out_file}")
            urlretrieve(url, out_file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--list', action='store_true', help='Show supported portrait datasets and official URLs')
    parser.add_argument('--verify', action='store_true', help='Verify local image counts under --data-dir')
    parser.add_argument('--dataset', choices=tuple(DATASETS.keys()), help='Print setup instructions for one dataset')
    parser.add_argument('--data-dir', default='./data', help='Root directory for local datasets')
    parser.add_argument('--fetch-metadata', action='store_true', help='Download directly hosted official metadata JSON if available')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.verify:
        cmd_verify(data_dir)
    elif args.dataset:
        cmd_download(args.dataset, data_dir, args.fetch_metadata)
    else:
        cmd_list()


if __name__ == '__main__':
    main()
