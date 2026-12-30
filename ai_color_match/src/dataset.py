#!/usr/bin/env python3
"""Forkserver-safe Four-Bucket Dataset for standalone `ai_color_match` training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

from .arch import INPUT_HW
from .teacher import SemanticMaskExtractor


def _load_rgb_512_upright(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load upright RGB uint8 `(256, 256, 3)` and `(512, 512, 3)` without flipping."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(im, dtype=np.uint8)
    h, w = arr.shape[:2]
    arr256 = cv2.resize(arr, (INPUT_HW[1], INPUT_HW[0]), interpolation=cv2.INTER_AREA if min(h, w) > 256 else cv2.INTER_LINEAR)
    arr512 = cv2.resize(arr, (512, 512), interpolation=cv2.INTER_AREA if min(h, w) > 512 else cv2.INTER_LINEAR)
    return arr256, arr512


def _make_spatial_distractor(
    rgb256: np.ndarray,
    sem4_16: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a layout-shifted view of `(rgb256, sem4_16)` with matching color grade."""
    do_flip = rng.random() < 0.7
    out = np.ascontiguousarray(rgb256[:, ::-1, :]) if do_flip else rgb256.copy()
    sem = np.ascontiguousarray(sem4_16[:, :, ::-1]) if do_flip else sem4_16.copy()
    h, w = out.shape[:2]
    crop_frac = rng.uniform(0.72, 0.88)
    ch, cw = max(64, int(round(h * crop_frac))), max(64, int(round(w * crop_frac)))
    y0 = rng.randint(0, max(0, h - ch))
    x0 = rng.randint(0, max(0, w - cw))
    patch = out[y0 : y0 + ch, x0 : x0 + cw]
    sh, sw = sem.shape[1], sem.shape[2]
    sy0 = min(sh - 1, int(y0 * sh / h))
    sx0 = min(sw - 1, int(x0 * sw / w))
    sy1 = min(sh, max(sy0 + 2, int((y0 + ch) * sh / h)))
    sx1 = min(sw, max(sx0 + 2, int((x0 + cw) * sw / w)))
    sem_crop = cv2.resize(sem[:, sy0:sy1, sx0:sx1].transpose(1, 2, 0), (sw, sh), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
    return cv2.resize(patch, (w, h), interpolation=cv2.INTER_LINEAR), np.ascontiguousarray(sem_crop)


def _to_chw_float(rgb_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb_u8.transpose(2, 0, 1))).float() / 255.0


class SpatialColorMatchDataset(Dataset):
    """Four-bucket forkserver-safe Dataset reading a portable `manifest.json`."""

    BUCKET_WEIGHTS = {
        "real_tst_strong": 0.30,
        "real_portrait_weak": 0.25,
        "petal_semantic_kd": 0.25,
        "hard_neg_identity": 0.20,
    }

    def __init__(
        self,
        *,
        manifest_path: str | Path,
        split: str = "train",
        samples_per_epoch: int = 3200,
        seed: int = 20261230,
        sem_cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        if split not in ("train", "val"):
            raise ValueError(f"Unsupported split: {split}")
        self.manifest_path = Path(manifest_path).resolve()
        self.base_dir = self.manifest_path.parent
        self.split = split
        self.samples_per_epoch = int(samples_per_epoch)
        self.seed = int(seed)
        self.epoch = 0
        self.sem_cache_dir = Path(sem_cache_dir) if sem_cache_dir is not None else (self.base_dir / "sem_cache")
        self._sem_extractor: SemanticMaskExtractor | None = None

        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        split_data = data[split]

        def _res(p: str) -> Path:
            pp = Path(p)
            return pp if pp.is_absolute() else (self.base_dir / pp)

        self.tst_triplets: list[tuple[str, str, str, str]] = []
        for r in split_data.get("tst_triplets", []):
            cp, rp, gp = _res(r["content"]), _res(r["reference"]), _res(r["gt"])
            if cp.is_file() and rp.is_file() and gp.is_file():
                sha = str(r.get("content_sha256") or hashlib.sha256(str(cp).encode()).hexdigest())
                self.tst_triplets.append((str(cp), str(rp), str(gp), sha))

        self.portrait_pool: list[tuple[str, str]] = []
        for r in split_data.get("portraits", []):
            pp = _res(r["path"] if isinstance(r, dict) else str(r))
            if pp.is_file():
                sha = str(r.get("sha256") if isinstance(r, dict) else hashlib.sha256(str(pp).encode()).hexdigest())
                self.portrait_pool.append((str(pp), sha))

        self.scene_pool: list[tuple[str, str]] = []
        for r in split_data.get("scenes", []):
            sp = _res(r["path"] if isinstance(r, dict) else str(r))
            if sp.is_file():
                sha = str(r.get("sha256") if isinstance(r, dict) else hashlib.sha256(str(sp).encode()).hexdigest())
                self.scene_pool.append((str(sp), sha))

        if not self.portrait_pool and self.tst_triplets:
            seen: set[str] = set()
            for cp, rp, _, c_sha in self.tst_triplets:
                if cp not in seen:
                    seen.add(cp)
                    self.portrait_pool.append((cp, c_sha))
                if rp not in seen:
                    seen.add(rp)
                    self.portrait_pool.append((rp, hashlib.sha256(rp.encode()).hexdigest()))
        if not self.scene_pool:
            self.scene_pool = list(self.portrait_pool)
        if not self.portrait_pool and not self.scene_pool:
            raise RuntimeError(f"No valid training/validation images in {self.manifest_path} split={split}")

        self._schedule: list[tuple[str, int]] = []
        self.set_epoch(0)

    def __getstate__(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["_sem_extractor"] = None
        return d

    def _get_sem_extractor(self) -> SemanticMaskExtractor:
        if self._sem_extractor is None:
            self._sem_extractor = SemanticMaskExtractor(cache_dir=self.sem_cache_dir, threads=2)
        return self._sem_extractor

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = random.Random(self.seed + self.epoch * 1009)
        buckets = list(self.BUCKET_WEIGHTS.keys())
        counts = {b: int(round(self.samples_per_epoch * w)) for b, w in self.BUCKET_WEIGHTS.items()}
        if not self.tst_triplets:
            counts["real_portrait_weak"] += counts.pop("real_tst_strong", 0)
        diff = self.samples_per_epoch - sum(counts.values())
        first_b = "real_tst_strong" if self.tst_triplets else "real_portrait_weak"
        counts[first_b] += diff

        sched: list[tuple[str, int]] = []
        for b, cnt in counts.items():
            if b in buckets and cnt > 0:
                for j in range(cnt):
                    sched.append((b, j))
        rng.shuffle(sched)
        self._schedule = sched

    def __len__(self) -> int:
        return len(self._schedule)

    def __getitem__(self, index: int) -> dict[str, Any]:
        bucket, sub_idx = self._schedule[index]
        rng = random.Random((self.seed * 31 + self.epoch * 9973 + index * 17 + sub_idx) & 0x7FFFFFFF)
        sem_ext = self._get_sem_extractor()

        if bucket == "real_tst_strong" and self.tst_triplets:
            c_p, r_p, g_p, c_sha = self.tst_triplets[rng.randrange(len(self.tst_triplets))]
            flip_src = rng.random() < 0.5
            flip_ref = rng.random() < 0.5
            src256, src512 = _load_rgb_512_upright(Path(c_p))
            gt256, _ = _load_rgb_512_upright(Path(g_p))
            ref256, ref512 = _load_rgb_512_upright(Path(r_p))
            r_sha = hashlib.sha256(r_p.encode("utf-8")).hexdigest()
            skin_s, sem_s = sem_ext.extract(src512, key_sha=c_sha)
            _, sem_r = sem_ext.extract(ref512, key_sha=r_sha)
            if flip_src:
                src256 = np.ascontiguousarray(src256[:, ::-1, :])
                gt256 = np.ascontiguousarray(gt256[:, ::-1, :])
                skin_s = np.ascontiguousarray(skin_s[:, ::-1])
                sem_s = np.ascontiguousarray(sem_s[:, :, ::-1])
            if flip_ref:
                ref256 = np.ascontiguousarray(ref256[:, ::-1, :])
                sem_r = np.ascontiguousarray(sem_r[:, :, ::-1])
            return {
                "bucket": bucket,
                "source": _to_chw_float(src256),
                "reference": _to_chw_float(ref256),
                "target": _to_chw_float(gt256),
                "skin_mask": torch.from_numpy(skin_s).unsqueeze(0),
                "sem4_src": torch.from_numpy(sem_s),
                "sem4_ref": torch.from_numpy(sem_r),
                "use_petal_target": torch.tensor(0, dtype=torch.int64),
                "is_weak_style": torch.tensor(0, dtype=torch.int64),
                "is_identity": torch.tensor(0, dtype=torch.int64),
            }

        if bucket == "hard_neg_identity":
            pool = self.portrait_pool if (rng.random() < 0.7 and self.portrait_pool) else self.scene_pool
            src_p, src_sha = pool[rng.randrange(len(pool))]
            flip_src = rng.random() < 0.5
            src256, src512 = _load_rgb_512_upright(Path(src_p))
            skin_s, sem_s = sem_ext.extract(src512, key_sha=src_sha)
            if flip_src:
                src256 = np.ascontiguousarray(src256[:, ::-1, :])
                skin_s = np.ascontiguousarray(skin_s[:, ::-1])
                sem_s = np.ascontiguousarray(sem_s[:, :, ::-1])
            src_t = _to_chw_float(src256)
            if rng.random() < 0.4:
                ref_t = src_t.clone()
                sem_r = torch.from_numpy(sem_s.copy())
                id_flag = 1
            else:
                ref256_dist, sem_r_np = _make_spatial_distractor(src256, sem_s, rng)
                ref_t = _to_chw_float(ref256_dist)
                sem_r = torch.from_numpy(sem_r_np)
                id_flag = 2
            return {
                "bucket": bucket,
                "source": src_t,
                "reference": ref_t,
                "target": src_t.clone(),
                "skin_mask": torch.from_numpy(skin_s).unsqueeze(0),
                "sem4_src": torch.from_numpy(sem_s),
                "sem4_ref": sem_r,
                "use_petal_target": torch.tensor(0, dtype=torch.int64),
                "is_weak_style": torch.tensor(0, dtype=torch.int64),
                "is_identity": torch.tensor(id_flag, dtype=torch.int64),
            }

        if bucket == "real_portrait_weak" and self.portrait_pool:
            src_p, src_sha = self.portrait_pool[rng.randrange(len(self.portrait_pool))]
            ref_pool = self.portrait_pool if rng.random() < 0.6 else self.scene_pool
            ref_p, ref_sha = ref_pool[rng.randrange(len(ref_pool))]
            if ref_p == src_p and len(ref_pool) > 1:
                ref_p, ref_sha = ref_pool[(rng.randrange(len(ref_pool)) + 1) % len(ref_pool)]
        else:
            pool_all = self.portrait_pool + self.scene_pool
            i1 = rng.randrange(len(pool_all))
            i2 = (i1 + 1 + rng.randrange(max(1, len(pool_all) - 1))) % len(pool_all)
            src_p, src_sha = pool_all[i1]
            ref_p, ref_sha = pool_all[i2]

        flip_src = rng.random() < 0.5
        flip_ref = rng.random() < 0.5
        src256, src512 = _load_rgb_512_upright(Path(src_p))
        ref256, ref512 = _load_rgb_512_upright(Path(ref_p))
        skin_s, sem_s = sem_ext.extract(src512, key_sha=src_sha)
        _, sem_r = sem_ext.extract(ref512, key_sha=ref_sha)
        if flip_src:
            src256 = np.ascontiguousarray(src256[:, ::-1, :])
            skin_s = np.ascontiguousarray(skin_s[:, ::-1])
            sem_s = np.ascontiguousarray(sem_s[:, :, ::-1])
        if flip_ref:
            ref256 = np.ascontiguousarray(ref256[:, ::-1, :])
            sem_r = np.ascontiguousarray(sem_r[:, :, ::-1])
        src_t = _to_chw_float(src256)
        ref_t = _to_chw_float(ref256)

        return {
            "bucket": bucket,
            "source": src_t,
            "reference": ref_t,
            "target": src_t.clone(),
            "skin_mask": torch.from_numpy(skin_s).unsqueeze(0),
            "sem4_src": torch.from_numpy(sem_s),
            "sem4_ref": torch.from_numpy(sem_r),
            "use_petal_target": torch.tensor(1 if bucket == "petal_semantic_kd" else 0, dtype=torch.int64),
            "is_weak_style": torch.tensor(1 if bucket == "real_portrait_weak" else 0, dtype=torch.int64),
            "is_identity": torch.tensor(0, dtype=torch.int64),
        }
