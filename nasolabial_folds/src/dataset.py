"""Forkserver-safe PyTorch dataset combining real portraits with Blender Cycles 3D shading."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from . import blender_transfer, observer, relight
from .grader import grade_face


def load_manifest(manifest_path: Path | str) -> tuple[list[dict], list[dict]]:
    """Load train and val sample records from a JSONL manifest produced by `prepare_index.py`."""
    p = Path(manifest_path)
    base_dir = p.parent
    train_rows, val_rows = [], []
    with p.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # Normalize relative paths against the manifest directory if not absolute
            img_p = Path(rec['image'])
            if not img_p.is_absolute():
                rec['image'] = str((base_dir / img_p).resolve())
            for key in ('label', 'landmarks'):
                if rec.get(key):
                    kp = Path(rec[key])
                    if not kp.is_absolute():
                        rec[key] = str((base_dir / kp).resolve())
            if rec.get('split') == 'val':
                val_rows.append(rec)
            else:
                train_rows.append(rec)
    return train_rows, val_rows


def _to_chw(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()


def _to_mask(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr)).bool()


class PortraitFoldDataset(Dataset):
    """Forkserver-safe lazy dataset mixing Blender Cycles 3D ratios and analytic relighting."""

    def __init__(
        self,
        records: list[dict],
        *,
        bank_dir: Path | str | None = None,
        seed: int = 20261229,
        augment: bool = True,
        blender_prob: float = 0.75,
        allow_deep_fallback: bool = True,
    ):
        self.records = list(records)
        self.bank_dir = str(Path(bank_dir)) if bank_dir else None
        self.seed = int(seed)
        self.augment = bool(augment)
        self.blender_prob = float(blender_prob if bank_dir else 0.0)
        self.allow_deep_fallback = bool(allow_deep_fallback)
        self.epoch = 0
        self._bank = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_bank'] = None
        return state

    def _get_bank(self):
        if self._bank is None and self.bank_dir is not None:
            self._bank = blender_transfer.BlenderCyclesBank(self.bank_dir)
        return self._bank

    def __len__(self) -> int:
        return len(self.records)

    def _observe(self, rec: dict) -> observer.Face:
        bgr = cv2.imread(rec['image'], cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise observer.ObservationError('U10:missing_image')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        kind = rec.get('landmark_type', 'lapa106')
        face_id = rec.get('id', Path(rec['image']).stem)
        if kind == 'lapa106':
            labels = cv2.imread(rec['label'], cv2.IMREAD_UNCHANGED)
            if labels is None or not Path(rec['landmarks']).is_file():
                raise observer.ObservationError('U10:missing_lapa_anno')
            points = np.loadtxt(rec['landmarks'], skiprows=1)
            return observer.observe_annotated(rgb, points, labels, face_id=face_id)
        if kind in ('lm194', 'mp478'):
            lm_path = Path(rec['landmarks'])
            if lm_path.suffix == '.npy':
                pts = np.load(lm_path).astype(np.float32)
            else:
                pts = np.asarray(json.loads(lm_path.read_text(encoding='utf-8')), dtype=np.float32)
            if kind == 'lm194':
                return observer.observe_lm194(rgb, pts, face_id=face_id)
            return observer.observe_mp478(rgb, pts, face_id=face_id)
        raise observer.ObservationError(f'U10:unsupported_landmark_type:{kind}')

    def _load_one(self, idx: int, rng: np.random.Generator) -> dict:
        rec = self.records[idx]
        face = self._observe(rec)
        graded = grade_face(face)
        if self.allow_deep_fallback and (graded['editable'].sum((1, 2)) < 64).any():
            lm_org = cv2.warpAffine((face.labels >= 2).astype(np.uint8), face.native_to_roi.astype(np.float32),
                                    (256, 256), flags=cv2.INTER_NEAREST, borderValue=0) > 0
            lm_guard = cv2.dilate(lm_org.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            skin_hull = cv2.warpAffine((face.labels >= 1).astype(np.uint8), face.native_to_roi.astype(np.float32),
                                       (256, 256), flags=cv2.INTER_NEAREST, borderValue=0) > 0
            yy, xx = np.indices((256, 256))
            nose_mid, mouth_mid = face.anchors_xy.mean(axis=0)
            mid_x = np.interp(yy, [nose_mid[1], mouth_mid[1]], [nose_mid[0], mouth_mid[0]])
            w_roi = face.native_face_width / face.native_px_per_roi_px
            orbital = np.zeros((256, 256), dtype=bool)
            for s_idx in range(2):
                eye_nat = face.landmarks_xy[(74, 83)[s_idx]]
                eye_roi = eye_nat @ face.native_to_roi[:, :2].T + face.native_to_roi[:, 2]
                orbital |= ((xx - eye_roi[0]) / (0.22 * w_roi)) ** 2 + ((yy - eye_roi[1]) / (0.16 * w_roi)) ** 2 <= 1.0
            geo_prot = lm_guard | orbital | (~skin_hull) | (np.abs(xx - mid_x) < 2)
            for s_idx in range(2):
                if graded['editable'][s_idx].sum() < 64:
                    side_ed = face.side_mask[s_idx] & ~geo_prot
                    if side_ed.sum() >= 64:
                        graded['editable'][s_idx] = side_ed
                        graded['protect'][s_idx] = face.side_mask[s_idx] & geo_prot
                        graded['ignore'][s_idx] = False
                        graded['quiet'][s_idx] = side_ed
                        graded['support'][s_idx] = False
                        graded['observable'][s_idx] = side_ed
        if graded['editable'].sum() < 64:
            raise observer.ObservationError('U04:tiny_editable')

        mode = float(rng.random())
        if mode < 0.08:
            levels = (float(rng.uniform(0.25, 1.0)), 0.0)
        elif mode < 0.16:
            levels = (0.0, float(rng.uniform(0.25, 1.0)))
        elif mode < 0.32:
            levels = (float(rng.uniform(0.10, 0.45)), float(rng.uniform(0.10, 0.45)))
        else:
            levels = (float(rng.uniform(0.25, 1.0)), float(rng.uniform(0.25, 1.0)))

        if float(rng.random()) < 0.25:
            strength = np.array([1.0, 1.0], dtype=np.float32)
        else:
            strength = np.array([rng.uniform(0.25, 1.0), rng.uniform(0.25, 1.0)], dtype=np.float32)

        view_seed = int(rng.integers(0, 2**31 - 1))
        aug_seed = int(rng.integers(0, 2**31 - 1))
        bank = self._get_bank()
        if bank is not None and float(rng.random()) < self.blender_prob:
            rig_idx = int(rng.integers(0, bank.num_rigs))
            ratio, bmask, banc = bank.get_rig(rig_idx)
            syn = blender_transfer.apply_blender_ratio(
                graded['rgb'],
                anchors_xy=graded['anchors_xy'],
                editable=graded['editable'],
                support=graded['support'],
                protect=graded['protect'],
                quiet=graded['quiet'],
                ignore=graded['ignore'],
                bank_ratio=ratio,
                bank_mask=bmask,
                bank_anchors=banc,
                levels=levels,
                aug_seed=aug_seed,
                clean=graded['clean'],
                augment=self.augment,
                observable=graded['observable'],
            )
            source_type = 0
        else:
            syn = relight.synthesize(
                graded['rgb'],
                anchors_xy=graded['anchors_xy'],
                editable=graded['editable'],
                support=graded['support'],
                protect=graded['protect'],
                quiet=graded['quiet'],
                ignore=graded['ignore'],
                view_seed=view_seed,
                aug_seed=aug_seed,
                levels=levels,
                clean=graded['clean'],
                heldout=False,
                augment=self.augment,
                observable=graded['observable'],
            )
            source_type = 1

        weak = [bool(s.get('weak', False)) for s in graded['sides']]
        if syn['flipped']:
            weak.reverse()

        return {
            'base': _to_chw(syn['base']),
            'injected': _to_chw(syn['injected']),
            'delta': _to_chw(syn['delta']),
            'editable': _to_mask(syn['editable']),
            'support': _to_mask(syn['support']),
            'protect': _to_mask(syn['protect']),
            'quiet': _to_mask(syn['quiet']),
            'ignore': _to_mask(syn['ignore']),
            'observable': _to_mask(syn['observable']),
            'valid': _to_mask(syn['valid']),
            'ring': _to_mask(syn['ring']),
            'clean': torch.from_numpy(np.ascontiguousarray(syn['clean'])).bool(),
            'native_weak': torch.tensor(weak, dtype=torch.bool),
            'strength': torch.from_numpy(strength),
            'source_type': torch.tensor(source_type, dtype=torch.int64),
        }

    def __getitem__(self, idx: int) -> dict:
        n = len(self.records)
        rng = np.random.Generator(np.random.PCG64(
            np.random.SeedSequence(self.seed + self.epoch * 1_000_003 + idx)
        ))
        for offset in range(24):
            try:
                return self._load_one((idx + offset * 7919) % n, rng)
            except observer.ObservationError:
                continue
        raise RuntimeError(f'24 consecutive observation failures starting at idx={idx}')
