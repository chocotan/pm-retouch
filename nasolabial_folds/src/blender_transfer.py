"""Transfer 3D Blender Cycles linear-irradiance shading ratios onto portrait ROIs."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


TRANSFER_VERSION = 'PM-Fold/blender-transfer-1'


def _generator(seed: int, stream: int) -> np.random.Generator:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('expected nonnegative integer seeds')
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int(seed), spawn_key=(stream,))))


class BlenderCyclesBank:
    """Forkserver-safe mmap reader for the Blender Cycles 3D shading-ratio bank."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self._meta = json.loads((self.root / 'meta.json').read_text(encoding='utf-8'))
        self.num_rigs = int(self._meta['num_rigs'])
        self._ratios = None
        self._masks = None
        self._anchors = None

    def _open(self):
        if self._ratios is None:
            self._ratios = np.load(self.root / 'ratios.npy', mmap_mode='r')
            self._masks = np.load(self.root / 'masks.npy', mmap_mode='r')
            self._anchors = np.load(self.root / 'anchors.npy', mmap_mode='r')

    def __getstate__(self):
        return {'root': self.root, '_meta': self._meta, 'num_rigs': self.num_rigs}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._ratios = None
        self._masks = None
        self._anchors = None

    def get_rig(self, index: int):
        self._open()
        idx = int(index) % self.num_rigs
        return (
            np.asarray(self._ratios[idx], dtype=np.float32),
            np.asarray(self._masks[idx], dtype=np.float32),
            np.asarray(self._anchors[idx], dtype=np.float32),
        )


def _fit_similarity(src_pts: np.ndarray, dst_pts: np.ndarray,
                    scale_jitter: float = 1.0, shift_xy: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    p0, p1 = src_pts[0].astype(np.float64), src_pts[1].astype(np.float64)
    q0, q1 = dst_pts[0].astype(np.float64), dst_pts[1].astype(np.float64)
    dp = p1 - p0
    dq = q1 - q0
    len_p = max(float(np.linalg.norm(dp)), 1e-6)
    len_q = max(float(np.linalg.norm(dq)), 1e-6)
    ux, uy = dp / len_p
    vx, vy = dq / len_q
    s = (len_q / len_p) * float(scale_jitter)
    cos_a = ux * vx + uy * vy
    sin_a = ux * vy - uy * vx
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64) * s
    mid_p = 0.5 * (p0 + p1)
    mid_q = 0.5 * (q0 + q1) + np.asarray(shift_xy, dtype=np.float64)
    t = mid_q - rot @ mid_p
    return np.hstack((rot, t[:, None])).astype(np.float32)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask
    for axis in (0, 1):
        padded = np.pad(out, ((radius, radius), (0, 0)) if axis == 0 else ((0, 0), (radius, radius)))
        out = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=axis).any(-1)
    return out


def _feather(editable: np.ndarray) -> np.ndarray:
    one = ~_dilate(~editable, 1)
    two = ~_dilate(~editable, 2)
    return (editable.astype(np.float32) + one + two) / 3.0


def _shade_linear(rgb: np.ndarray, change: np.ndarray) -> np.ndarray:
    shaded = rgb.copy()
    active = np.abs(change).max(axis=-1) > 0
    if not active.any():
        return shaded
    c = rgb[active].astype(np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    linear = np.maximum(0.0, linear * (1.0 + change[active].astype(np.float64)))
    encoded = np.where(linear <= 0.0031308, 12.92 * linear,
                       1.055 * np.power(np.maximum(linear, 1e-12), 1.0 / 2.4) - 0.055)
    shaded[active] = (255.0 * encoded).astype(np.float32)
    return shaded


def _augmentation(aug_seed: int, augment: bool):
    rng = _generator(aug_seed, 3)
    flip = bool(augment and rng.random() < 0.5)
    exposure = rng.uniform(0.82, 1.04) if augment else 1.0
    warmth = rng.uniform(-0.025, 0.025) if augment else 0.0
    gain = np.float32([1.0 + warmth, 1.0, 1.0 - warmth]) * exposure
    blur = rng.uniform(0.0, 0.35) if augment else 0.0
    return flip, gain, blur


def _display(rgb: np.ndarray, gain: np.ndarray, blur: float) -> np.ndarray:
    if blur:
        p = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode='reflect')
        a = (p[:, :-2] + 2.0 * p[:, 1:-1] + p[:, 2:]) * 0.25
        soft = (a[:-2] + 2.0 * a[1:-1] + a[2:]) * 0.25
        rgb = rgb + blur * (soft - rgb)
    return np.rint((rgb * gain).clip(0.0, 255.0))


def _saturated(rgb: np.ndarray) -> np.ndarray:
    return ((rgb <= 0.0) | (rgb >= 255.0)).any(-1)


def apply_blender_ratio(
    rgb: np.ndarray,
    *,
    anchors_xy,
    editable: np.ndarray,
    support: np.ndarray,
    protect: np.ndarray,
    quiet: np.ndarray,
    ignore: np.ndarray,
    bank_ratio: np.ndarray,
    bank_mask: np.ndarray,
    bank_anchors: np.ndarray,
    levels,
    aug_seed: int,
    clean=(False, False),
    augment: bool = True,
    observable=None,
) -> dict:
    """Apply a Blender Cycles 3D shading ratio onto a 256x256 portrait ROI."""
    anchors = np.asarray(anchors_xy, dtype=np.float32)
    levels = np.asarray(levels, dtype=np.float32)
    clean = np.asarray(clean, dtype=bool)
    masks = dict(
        editable=editable.copy(),
        support=support.copy(),
        protect=protect.copy(),
        quiet=quiet.copy(),
        ignore=ignore.copy(),
        observable=(editable if observable is None else observable).copy(),
    )
    flip, gain, blur = _augmentation(aug_seed, augment)
    rng = _generator(aug_seed, 4)
    base_q = _display(rgb, gain, blur)
    base = base_q if augment else rgb.copy()
    native_clip = _saturated(rgb)
    display_clip = _saturated(base_q)
    masks['observable'] = masks['observable'] & ~(native_clip | display_clip)
    injected = base.copy()
    for key in ('valid', 'clipped', 'lost', 'ring', 'occluded'):
        masks[key] = np.zeros_like(editable)
    status = []

    for i, (points, level) in enumerate(zip(anchors, levels)):
        if level == 0:
            status.append('zero_level')
            continue
        if (points < 0).any() or (points > 255).any() or points[1, 1] - points[0, 1] < 4:
            status.append('unusable_geometry')
            continue
        scale_j = float(rng.uniform(0.94, 1.06)) if augment else 1.0
        shift_j = (float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-1.5, 1.5))) if augment else (0.0, 0.0)
        mat = _fit_similarity(bank_anchors[i], points, scale_jitter=scale_j, shift_xy=shift_j)
        warped_ratio = cv2.warpAffine(
            bank_ratio, mat, (256, 256), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(1.0, 1.0, 1.0),
        )
        warped_mask = cv2.warpAffine(
            bank_mask[i], mat, (256, 256), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        band = warped_mask > 0.10
        masks['occluded'][i] = band & ~editable[i]
        requested = band & editable[i]
        if not requested.any():
            status.append('no_visible_skin')
            continue
        change = (warped_ratio - 1.0) * (level * _feather(editable[i]) * warped_mask * band)[..., None]
        shaded = _shade_linear(rgb, change)
        tainted = native_clip | _saturated(shaded)
        if blur:
            tainted = _dilate(tainted, 1)
        trial = _display(shaded.clip(0.0, 255.0), gain, blur)
        clipped = requested & (tainted | display_clip | _saturated(trial))
        changed = (trial != base_q).any(-1)
        valid = requested & ~clipped & changed
        masks['valid'][i] = valid
        masks['clipped'][i] = clipped
        masks['lost'][i] = requested & ~clipped & ~changed
        if not valid.any():
            status.append('saturated' if clipped[requested].all() else 'unmeasurable')
            continue
        injected[valid] = base[valid] + (trial[valid] - base_q[valid])
        masks['ring'][i] = _dilate(requested, 4) & quiet[i] & ~requested
        status.append('measurable')

    if flip:
        base, injected = base[:, ::-1].copy(), injected[:, ::-1].copy()
        masks = {k: m[::-1, :, ::-1].copy() for k, m in masks.items()}
        levels, clean = levels[::-1].copy(), clean[::-1].copy()
        anchors = anchors[::-1].copy()
        anchors[..., 0] = 255.0 - anchors[..., 0]
        status.reverse()
    delta = injected - base
    stats = {k: masks[k].sum((1, 2)).tolist() for k in ('valid', 'clipped', 'lost', 'occluded', 'ring')}
    stats.update(
        version=TRANSFER_VERSION,
        status=status,
        flipped=flip,
        gain=gain.tolist(),
        blur=float(blur),
        weak=(masks['valid'] & (np.abs(delta).max(-1) < 3.0)).sum((1, 2)).tolist(),
        small=[0 < cnt < 40 for cnt in stats['valid']],
    )
    return dict(
        base=base, injected=injected, delta=delta, anchors_xy=anchors, levels=levels,
        flipped=flip, clean=clean, stats=stats, **masks,
    )


def signed_diff_vis(a: np.ndarray, b: np.ndarray, gain: float = 8.0) -> np.ndarray:
    """Amber = brightened (b > a), Cyan = darkened (b < a), neutral gray = 0."""
    diff = (b.astype(np.float32) - a.astype(np.float32)).mean(axis=-1) * gain
    out = np.full(a.shape, 128.0, dtype=np.float32)
    pos = np.clip(diff, 0.0, 127.0)
    neg = np.clip(-diff, 0.0, 127.0)
    out[..., 0] += pos - neg
    out[..., 1] += 0.55 * pos + 0.35 * neg
    out[..., 2] += -pos + neg
    return np.clip(out, 0, 255).astype(np.uint8)
