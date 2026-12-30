"""Standalone per-side nasolabial fold contrast & safety grader."""
from __future__ import annotations

import cv2
import numpy as np

from .observer import Face


OBSERVATION = {
    'minimum_confidence': 0.80,
    'minimum_coverage': 0.60,
    'minimum_direction': 0.55,
    'minimum_native_length': 14.0,
    'maximum_small_width': 220.0,
    'quiet_u8': 0.45,
    'positive_u8': 0.50,
    'weak_u8': 3.0,
    'deep_u8': 8.0,
    'small_native_area': 40.0,
    'maximum_cross_contrast_u8': 35.0,
}


def _uncertain_detail(face: Face, side: int, skin: np.ndarray, y: np.ndarray, smooth: np.ndarray) -> np.ndarray:
    yy, xx = np.indices(skin.shape)
    a, b = face.anchors_xy[side]
    w = face.native_face_width / face.native_px_per_roi_px
    outside = (yy < a[1] - 0.045 * w) | (yy > b[1] + 0.050 * w)
    lateral = (2 * side - 1) * (xx - 0.5 * (a[0] + b[0]))
    ref = skin & (lateral > 0.06 * w) & ~outside
    if ref.sum() < 64:
        return np.ones_like(skin)

    def mean(z):
        return cv2.blur(z, (11, 11))

    gx, gy = np.gradient(y)
    u, v = mean(gx * gx), mean(gy * gy)
    coherence = np.hypot(u - v, 2 * mean(gx * gy)) / (u + v + 1e-6)
    energy = np.sqrt(np.maximum(mean((y - smooth) ** 2), 0.0))
    textured = (energy > max(4.0, 2.5 * float(np.median(energy[ref])))) & (coherence < 0.65)
    dark = mean(y) < 0.55 * np.median(y[ref])
    suspect = (dark | textured) & skin

    native = face.landmarks_xy[(74, 83)[side]]
    eye = native @ face.native_to_roi[:, :2].T + face.native_to_roi[:, 2]
    orbital = ((xx - eye[0]) / (0.22 * w)) ** 2 + ((yy - eye[1]) / (0.16 * w)) ** 2 <= 1.0
    return orbital | (cv2.dilate(suspect.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)


def _profile(face: Face, side: int, skin: np.ndarray, y: np.ndarray, smooth: np.ndarray,
             area: np.ndarray, risk: np.ndarray) -> dict:
    p = OBSERVATION
    a, b = np.asarray(face.anchors_xy[side], np.float32)
    length = float(np.linalg.norm(b - a))
    scale = float(face.native_px_per_roi_px)
    score = float(face.confidence[side])
    info = dict(
        native_face_width=float(face.native_face_width),
        confidence=score,
        visible_px=int(skin.sum()),
        visible_native_px=float(skin.sum() * scale ** 2),
        coverage=0.0, direction=0.0, texture_u8=None, contrast_u8=None,
        length_px=0.0, roi_area_px=0, native_area_px=0.0,
        small=False, weak=False, grade='X', action='abstain',
        reason='U02:geometry', profiles=0, valid_profiles=0,
    )
    if face.reasons[side]:
        info['reason'] = face.reasons[side]
        return info
    if (not np.isfinite(length) or score < p['minimum_confidence'] or length < 14
            or b[1] <= a[1] or length * scale < p['minimum_native_length']):
        return info
    tangent = (b - a) / length
    normal = np.array([-tangent[1], tangent[0]], np.float32)
    t = np.linspace(0.04, 0.96, max(12, min(48, int(length / 2))), dtype=np.float32)
    width = float(np.clip(0.08 * length, 3.0, 8.0))
    span = int(np.clip(0.14 * length, 4, 14))
    offsets = np.arange(-span, span + 1, dtype=np.float32)
    line = a + t[:, None] * (b - a)
    points = line[:, None, None, :] + normal * (
        offsets[None, :, None, None] + np.linspace(-width, width, 9, dtype=np.float32)[None, None, :, None]
    )
    xy = points.reshape(len(t), -1, 2).astype(np.float32)

    def read(img):
        return cv2.remap(img, xy, None, cv2.INTER_LINEAR).reshape(len(t), -1, 9)

    safe = cv2.erode(skin.astype(np.float32), np.ones((7, 7), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    valid = (read(safe) == 1.0).all(axis=-1)
    seen = valid.any(axis=1)
    info.update(coverage=float(seen.mean()), profiles=len(t), valid_profiles=int(seen.sum()))
    if info['coverage'] < p['minimum_coverage']:
        info['reason'] = 'U04:insufficient_visible_profile'
        return info
    curves = read(smooth)
    left, centre, right = curves[:, :, 0], curves[:, :, 4], curves[:, :, -1]
    depth = 0.5 * (left + right) - centre
    trough = np.minimum(left, right) - centre
    ranked = np.where(valid, trough, -np.inf)
    best = np.argmax(ranked - 0.025 * np.abs(offsets), axis=1)
    ix = np.arange(len(t)), best
    d, k = depth[ix], trough[ix]
    positions = points[ix][:, 4]
    info['texture_u8'] = float(np.sqrt(np.mean(np.square((read(y) - curves)[ix][seen]))))

    uncertain = read(risk.astype(np.float32))[ix].max(-1) > 0
    safe_seen = seen & ~uncertain
    info.update(rejected_normals=int((seen & uncertain).sum()), valid_profiles=int(safe_seen.sum()),
                coverage=float(safe_seen.mean()))
    if info['coverage'] < p['minimum_coverage']:
        info['reason'] = 'U04:uncertain_detail'
        return info
    good = seen & (d >= p['positive_u8']) & (k >= 0.25 * d) & (k > 0)
    pairs = good[1:] & good[:-1] & (np.abs(np.diff(best)) <= max(2.0, width * 0.55))
    active = np.r_[False, pairs] | np.r_[pairs, False]
    if (active & uncertain).any():
        info['reason'] = 'U04:detail_crosses_trough'
        return info
    n = int(active.sum())
    direction = n / max(int(good.sum()), 1)
    info['direction'] = direction
    info['measured_profiles'] = n
    if n < 4 or direction < p['minimum_direction']:
        if (n == 0 and not (uncertain & seen).any()
                and np.quantile(k[seen], 0.90) < p['quiet_u8']
                and np.quantile(np.abs((right - left)[ix][seen]), 0.90) < p['maximum_cross_contrast_u8']):
            info.update(grade='V0', action='preserve', reason='visible_without_trough')
        else:
            info['reason'] = 'U06:photometry_direction_conflict'
        return info
    contrast = float(np.median(d[active]))
    info.update(
        contrast_u8=contrast,
        length_px=float(pairs.sum() * np.linalg.norm(line[1] - line[0]) * scale),
        bottom_u8=float(np.median(centre[ix][active])),
        flank_u8=[float(np.median(f[ix][active])) for f in (left, right)],
    )
    if contrast > p['maximum_cross_contrast_u8']:
        info['reason'] = 'U06:edge_or_occlusion'
        return info
    disk = np.zeros(area.shape, np.uint8)
    for x, yy in np.rint(positions[active]).astype(int):
        cv2.circle(disk, (int(x), int(yy)), max(1, round(width / 2)), 1, -1)
    area[:] = (disk > 0) & skin
    retained_px = int((area & ~risk).sum())
    native_area = float(retained_px * scale ** 2)
    if not retained_px:
        info['reason'] = 'U04:no_visible_support'
        return info
    small = native_area < p['small_native_area']
    short = n < 0.4 * seen.sum()
    weak = contrast < p['weak_u8'] or short or small
    deep = contrast >= p['deep_u8'] and n >= 0.65 * seen.sum()
    info.update(
        grade='V1' if weak else 'V3' if deep else 'V2',
        action='lighten_gently' if weak else 'attenuate',
        reason='aligned_trough',
        weak=bool(weak),
        short=bool(short),
        small=small,
        roi_area_px=retained_px,
        native_area_px=native_area,
    )
    return info


def grade_face(face: Face) -> dict:
    """Grade an observed portrait ROI into support, quiet, protect, and ignore masks."""
    rgb = np.asarray(face.rgb)
    own, protect, hidden = map(np.asarray, (face.side_mask, face.protect, face.ignore))
    y = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    smooth = cv2.GaussianBlur(y, (7, 7), 1.2)
    skin = own & ~(protect | hidden) & ((rgb > 0) & (rgb < 255)).all(-1)
    protect = protect & ~hidden
    observable = np.zeros_like(skin)
    support = np.zeros_like(skin)
    quiet = np.zeros_like(skin)
    sides = []
    for j in range(2):
        risk = _uncertain_detail(face, j, skin[j], y, smooth)
        info = _profile(face, j, skin[j], y, smooth, support[j], risk)
        info['uncertain_detail_px'] = int((risk & skin[j]).sum())
        if info['grade'] != 'X':
            observable[j] = skin[j] & ~risk
            outside = cv2.dilate(support[j].astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
            quiet[j] = observable[j] & outside & (np.abs(y - smooth) < OBSERVATION['weak_u8'])
        support[j] &= ~risk
        sides.append(info)
    editable = support | quiet
    ignore = own & ~(protect | editable)
    for j, s in enumerate(sides):
        s.update(protect_px=int(protect[j].sum()), quiet_px=int(quiet[j].sum()),
                 ignore_px=int(ignore[j].sum()), side=('left', 'right')[j])
    return dict(
        rgb=rgb,
        face_id=str(face.face_id),
        anchors_xy=np.asarray(face.anchors_xy, np.float32),
        editable=editable,
        protect=protect,
        ignore=ignore,
        support=support,
        quiet=quiet,
        observable=observable,
        clean=np.zeros(2, bool),
        sides=tuple(sides),
        cues=tuple(sorted(face.cues)),
    )
