#!/usr/bin/env python3
"""Forkserver-safe Four-Bucket Pure-Lightroom Dataset (`pickle < 20 MB`) for standalone `ai_color_match`."""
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
from .semantics import SemanticMaskExtractor


def _load_rgb_512_upright(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.asarray(im, dtype=np.uint8)
    h, w = arr.shape[:2]
    arr256 = cv2.resize(arr, (INPUT_HW[1], INPUT_HW[0]), interpolation=cv2.INTER_AREA if min(h, w) > 256 else cv2.INTER_LINEAR)
    arr512 = cv2.resize(arr, (512, 512), interpolation=cv2.INTER_AREA if min(h, w) > 512 else cv2.INTER_LINEAR)
    return arr256, arr512


def _make_spatial_distractor(rgb256: np.ndarray, sem4_16: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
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
    """Pure-Lightroom four-bucket Dataset reading a portable `manifest.json`."""

    BUCKET_WEIGHTS = {
        "real_tst_strong": 0.42,
        "real_tst_cross_preset": 0.30,
        "same_preset_cross_content": 0.13,
        "hard_neg_identity": 0.15,
    }

    def __init__(
        self,
        *,
        manifest_path: str | Path,
        split: str = "train",
        samples_per_epoch: int = 8000,
        seed: int = 20261231,
        sem_cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__()
        if split not in ("train", "val"):
            raise ValueError(f"Unsupported split: {split}")
        self.manifest_path = str(Path(manifest_path).resolve())
        self.base_dir = str(Path(self.manifest_path).parent)
        self.split = split
        self.samples_per_epoch = int(samples_per_epoch)
        self.seed = int(seed)
        self.epoch = 0
        self.sem_cache_dir = str(Path(sem_cache_dir) if sem_cache_dir is not None else (Path(self.base_dir) / "sem_cache"))
        self._sem_extractor: SemanticMaskExtractor | None = None
        self._tst_triplets: list[tuple[str, str, str, str, str, str]] | None = None
        self._same_preset_triplets: list[tuple[str, str, str, str, str, str]] | None = None
        self._cross_groups: list[list[tuple[str, str, str, str, str, str]]] | None = None
        self._portrait_pool: list[tuple[str, str]] | None = None
        self._scene_pool: list[tuple[str, str]] | None = None

        self._ensure_loaded()
        assert self._tst_triplets is not None
        if not self._tst_triplets:
            raise RuntimeError(f"No valid TST triplets found in {self.manifest_path} split={split}")
        self._schedule: list[tuple[str, int]] = []
        self.set_epoch(0)

    def _ensure_loaded(self) -> None:
        if (
            self._tst_triplets is not None
            and self._same_preset_triplets is not None
            and self._cross_groups is not None
            and self._portrait_pool is not None
            and self._scene_pool is not None
        ):
            return
        data = json.loads(Path(self.manifest_path).read_text(encoding="utf-8"))
        split_data = data[self.split]
        bdir = Path(self.base_dir)

        def _res(p: str) -> Path:
            pp = Path(p)
            return pp if pp.is_absolute() else (bdir / pp)

        triplets: list[tuple[str, str, str, str, str, str]] = []
        same_preset: list[tuple[str, str, str, str, str, str]] = []
        by_content: dict[str, list[tuple[str, str, str, str, str, str]]] = {}
        for r in split_data.get("tst_triplets", []):
            cp, rp, gp = _res(r["content"]), _res(r["reference"]), _res(r["gt"])
            if cp.is_file() and rp.is_file() and gp.is_file():
                c_s, r_s, g_s = str(cp), str(rp), str(gp)
                c_sha = str(r.get("content_sha256") or hashlib.sha256(c_s.encode()).hexdigest())
                r_sha = str(r.get("reference_sha256") or hashlib.sha256(r_s.encode()).hexdigest())
                g_sha = str(r.get("gt_sha256") or hashlib.sha256(g_s.encode()).hexdigest())
                rec = (c_s, r_s, g_s, c_sha, r_sha, g_sha)
                triplets.append(rec)
                if rp.stem.split("_")[-1] == gp.stem.split("_")[-1]:
                    same_preset.append(rec)
                by_content.setdefault(c_s, []).append(rec)

        portraits: list[tuple[str, str]] = []
        for r in split_data.get("portraits", []):
            pp = _res(r["path"] if isinstance(r, dict) else str(r))
            if pp.is_file():
                sha = str(r.get("sha256") if isinstance(r, dict) else hashlib.sha256(str(pp).encode()).hexdigest())
                portraits.append((str(pp), sha))

        scenes: list[tuple[str, str]] = []
        for r in split_data.get("scenes", []):
            sp = _res(r["path"] if isinstance(r, dict) else str(r))
            if sp.is_file():
                sha = str(r.get("sha256") if isinstance(r, dict) else hashlib.sha256(str(sp).encode()).hexdigest())
                scenes.append((str(sp), sha))

        if not portraits:
            seen: set[str] = set()
            for c_s, r_s, _, c_sha, r_sha, _ in triplets:
                if c_s not in seen:
                    seen.add(c_s)
                    portraits.append((c_s, c_sha))
                if r_s not in seen:
                    seen.add(r_s)
                    portraits.append((r_s, r_sha))
        if not scenes:
            scenes = list(portraits)

        self._tst_triplets = triplets
        self._same_preset_triplets = same_preset if same_preset else triplets
        self._cross_groups = [lst for lst in by_content.values() if len({rec[2] for rec in lst}) >= 2]
        self._portrait_pool = portraits
        self._scene_pool = scenes

    def __getstate__(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["_sem_extractor"] = None
        d["_tst_triplets"] = None
        d["_same_preset_triplets"] = None
        d["_cross_groups"] = None
        d["_portrait_pool"] = None
        d["_scene_pool"] = None
        return d

    def _get_sem_extractor(self) -> SemanticMaskExtractor:
        if self._sem_extractor is None:
            self._sem_extractor = SemanticMaskExtractor(cache_dir=Path(self.sem_cache_dir), threads=2)
        return self._sem_extractor

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = random.Random(self.seed + self.epoch * 1009)
        buckets = list(self.BUCKET_WEIGHTS.keys())
        counts = {b: int(round(self.samples_per_epoch * w)) for b, w in self.BUCKET_WEIGHTS.items()}
        diff = self.samples_per_epoch - sum(counts.values())
        counts["real_tst_strong"] += diff

        sched: list[tuple[str, int]] = []
        for b in buckets:
            for j in range(max(0, counts[b])):
                sched.append((b, j))
        rng.shuffle(sched)
        self._schedule = sched

    def __len__(self) -> int:
        return len(self._schedule)

    def __getitem__(self, index: int) -> dict[str, Any]:
        self._ensure_loaded()
        assert (
            self._tst_triplets is not None
            and self._same_preset_triplets is not None
            and self._cross_groups is not None
            and self._portrait_pool is not None
            and self._scene_pool is not None
        )
        bucket, sub_idx = self._schedule[index]
        rng = random.Random((self.seed * 31 + self.epoch * 9973 + index * 17 + sub_idx) & 0x7FFFFFFF)
        sem_ext = self._get_sem_extractor()

        if bucket in ("real_tst_strong", "real_tst_cross_preset"):
            if bucket == "real_tst_cross_preset" and self._cross_groups:
                grp = self._cross_groups[rng.randrange(len(self._cross_groups))]
                idx1 = rng.randrange(len(grp))
                _, _, c_p, _, _, c_sha = grp[idx1]
                cand = [i for i in range(len(grp)) if grp[i][2] != c_p]
                idx2 = cand[rng.randrange(len(cand))]
                _, r_p, g_p, _, r_sha, _ = grp[idx2]
            else:
                c_p, r_p, g_p, c_sha, r_sha, _ = self._tst_triplets[rng.randrange(len(self._tst_triplets))]
            same_preset_flag = 1 if Path(r_p).stem.split("_")[-1] == Path(g_p).stem.split("_")[-1] else 0
            flip_src = rng.random() < 0.5
            flip_ref = rng.random() < 0.5
            src256, src512 = _load_rgb_512_upright(Path(c_p))
            gt256, _ = _load_rgb_512_upright(Path(g_p))
            ref256, ref512 = _load_rgb_512_upright(Path(r_p))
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
                "is_identity": torch.tensor(0, dtype=torch.int64),
                "same_preset_pair": torch.tensor(same_preset_flag, dtype=torch.int64),
            }

        if bucket == "same_preset_cross_content":
            _, r_p, g_p, _, r_sha, g_sha = self._same_preset_triplets[rng.randrange(len(self._same_preset_triplets))]
            if rng.random() < 0.5:
                src_p, src_sha, ref_p, ref_sha = g_p, g_sha, r_p, r_sha
            else:
                src_p, src_sha, ref_p, ref_sha = r_p, r_sha, g_p, g_sha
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
            return {
                "bucket": bucket,
                "source": src_t,
                "reference": _to_chw_float(ref256),
                "target": src_t.clone(),
                "skin_mask": torch.from_numpy(skin_s).unsqueeze(0),
                "sem4_src": torch.from_numpy(sem_s),
                "sem4_ref": torch.from_numpy(sem_r),
                "is_identity": torch.tensor(3, dtype=torch.int64),
                "same_preset_pair": torch.tensor(1, dtype=torch.int64),
            }

        pool = self._portrait_pool if (rng.random() < 0.7 and self._portrait_pool) else self._scene_pool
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
            "is_identity": torch.tensor(id_flag, dtype=torch.int64),
            "same_preset_pair": torch.tensor(0, dtype=torch.int64),
        }
