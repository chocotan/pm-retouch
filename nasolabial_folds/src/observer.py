"""PM-Fold/1 lower-face ROI observer for 106-point (LaPa) and 194-point landmarks."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


LABELS = ('background', 'skin', 'screen_left_brow', 'screen_right_brow',
          'screen_left_eye', 'screen_right_eye', 'nose', 'upper_lip',
          'inner_mouth', 'lower_lip', 'hair')
_NOSE_RING_194 = np.array([60, 61, 62, 63, 64, 58, 71, 70, 69, 68, 67], dtype=np.int64)
_SIZE = 256


class ObservationError(ValueError):
    """Raised when face geometry, visibility, or input array contracts fail."""


@dataclass(frozen=True, slots=True)
class Face:
    face_id: str
    rgb: np.ndarray                 # sRGB FP32 HWC, [0, 255], 256 x 256
    anchors_xy: np.ndarray          # [2, 2, 2] screen-left/right, (ala, corner), xy
    side_mask: np.ndarray           # [2, H, W] bool
    protect: np.ndarray             # [2, H, W] bool visible organs & guard margins
    ignore: np.ndarray              # [2, H, W] bool out-of-frame / occluder
    native_face_width: float
    native_px_per_roi_px: float
    confidence: tuple[float, float]
    reasons: tuple[str, str]
    cues: tuple[str, ...]
    native_to_roi: np.ndarray       # FP64 [2, 3]
    roi_to_native: np.ndarray       # FP64 [2, 3]
    native_anchors_xy: np.ndarray
    landmarks_xy: np.ndarray        # [106, 2] LaPa-compatible landmarks
    labels: np.ndarray              # uint8 label map in native space


def _sample(rgb: np.ndarray, labels: np.ndarray, inverse: np.ndarray, extra_ignore=None):
    yy, xx = np.indices((_SIZE, _SIZE), dtype=np.float64)
    xy = np.stack((xx, yy), axis=-1) @ inverse[:, :2].T + inverse[:, 2]
    crop = cv2.remap(rgb.astype(np.float32), xy.astype(np.float32), None,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    h, w = labels.shape
    x, y = np.floor(xy).astype(np.int32).transpose(2, 0, 1)
    hidden = (x < 0) | (y < 0) | (x + 1 >= w) | (y + 1 >= h)
    features = np.zeros_like(hidden)
    clipped = np.zeros_like(hidden)
    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        idx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
        values, colors = labels[idx], rgb[idx]
        hidden |= values == 0
        features |= values >= 2
        clipped |= ((colors == 0) | (colors == 255)).any(axis=2)
        if extra_ignore is not None:
            hidden |= extra_ignore[idx]

    contrast = crop - cv2.GaussianBlur(crop, (11, 11), 2.0)
    suspect = (np.ptp(contrast, axis=2) > 20) | (np.abs(contrast).max(axis=2) > 30)
    hidden |= ~features & (clipped | suspect)
    guard = cv2.dilate((features | hidden).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return crop, hidden, guard & ~hidden, xx, yy


def _near(labels: np.ndarray, point: np.ndarray, radius: int, classes) -> bool:
    x, y = np.rint(point).astype(int)
    patch = labels[max(y - radius, 0):y + radius + 1, max(x - radius, 0):x + radius + 1]
    return bool(np.isin(patch, classes).any())


def _frame_106(points: np.ndarray):
    axis = points[83] - points[74]
    eye_gap = float(np.linalg.norm(axis))
    if eye_gap < 12 or axis[0] < 0.70 * eye_gap:
        raise ObservationError('U02:eye_orientation')
    x, y = axis / eye_gap
    axes = np.array([[x, y], [-y, x]])
    aligned = points @ axes.T
    width = float(np.ptp(aligned[:33, 0]))
    if width < 64 or not 0.12 * width < eye_gap < 0.70 * width:
        raise ObservationError('U02:face_scale')
    if (any(aligned[i, 0] >= aligned[j, 0] for i, j in ((0, 32), (57, 63), (84, 90)))
            or not aligned[74, 1] < aligned[54, 1] < aligned[98, 1] < aligned[16, 1]):
        raise ObservationError('U02:landmark_order')

    anchors = aligned[[[57, 84], [63, 90]]].copy()
    anchors[:, :, 0] += width * np.array([[-0.025, -0.04], [0.025, 0.04]])
    anchors[:, 1, 1] += 0.015 * width
    center = anchors.mean(axis=(0, 1))
    span = max(0.78 * width, 2 * float(np.abs(anchors - center).max()) + 0.18 * width)
    scale = float(span / _SIZE)
    matrix = np.column_stack((axes / scale, (_SIZE - 1) / 2 - center / scale))
    native = anchors @ axes
    return width, scale, matrix, native, native @ matrix[:, :2].T + matrix[:, 2]


def _visibility_106(side: int, marks: np.ndarray, chord: np.ndarray, skin: np.ndarray,
                    labels: np.ndarray, points: np.ndarray, width: float, scale: float):
    eye, ala, corner = ((74, 57, 84), (83, 63, 90))[side]
    radius = max(1, round(0.012 * width))
    if not (_near(labels, points[eye], radius, (4 + side,))
            and _near(labels, points[ala], radius, (6,))
            and _near(labels, points[corner], radius, (7, 8, 9))):
        return 0.0, 'U04:occluded_landmark'
    a, b = chord
    if b[1] - a[1] < 0.025 * width / scale or float(np.linalg.norm(b - a)) * scale < 14:
        return 0.0, 'U02:short_or_inverted_profile'
    direction = 2 * side - 1
    jaw = marks[:17] if side == 0 else marks[16:33]
    clearance = (jaw[:, 0] - marks[ala, 0]) * direction
    band = np.abs(jaw[:, 1] - marks[ala, 1]) < 0.10 * width / scale
    if not band.any() or float(clearance[band].max()) < 0.085 * width / scale:
        return 0.0, 'U04:far_side_contour'
    line = np.linspace(a, b, 21)[2:-2]
    xs = line[:, :1] + direction * (width / scale) * np.linspace(0.0, 0.045, 7)
    ys = np.broadcast_to(line[:, 1:], xs.shape)
    observed = cv2.remap(skin.astype(np.uint8), xs.astype(np.float32), ys.astype(np.float32),
                         cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    score = float((observed.sum(axis=1) >= 5).mean())
    return score, '' if score >= 0.8 else 'U04:insufficient_skin_clearance'


def observe_annotated(rgb: np.ndarray, landmarks_xy: np.ndarray, labels: np.ndarray,
                      *, face_id: str, native_ignore=None) -> Face:
    """Observe a portrait with LaPa-106 landmarks and 11-class semantic parsing."""
    rgb, labels = np.asarray(rgb), np.asarray(labels)
    points = np.asarray(landmarks_xy, np.float64)
    if (not isinstance(face_id, str) or not face_id or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2
            or labels.shape != rgb.shape[:2] or labels.dtype != np.uint8
            or labels.max() >= len(LABELS)):
        raise ObservationError('U10:invalid_image_or_label_contract')
    if native_ignore is not None and (np.shape(native_ignore) != labels.shape
                                      or np.asarray(native_ignore).dtype != bool):
        raise ObservationError('U10:invalid_ignore_contract')
    if (points.shape != (106, 2) or not np.isfinite(points).all() or (points < 0).any()
            or (points >= labels.shape[::-1]).any()):
        raise ObservationError('U02:invalid_landmarks')
    width, scale, forward, native, anchors = _frame_106(points)
    radius = max(1, round(0.012 * width))
    if not (_near(labels, points[54], radius, (6,)) and np.any(labels == 1)):
        raise ObservationError('U01:face_semantics_missing')
    inverse = cv2.invertAffineTransform(forward)
    marks = points @ forward[:, :2].T + forward[:, 2]
    crop, hidden, guarded, x, y = _sample(rgb, labels, inverse, native_ignore)
    nose, mouth = anchors.mean(axis=0)
    if mouth[1] <= nose[1]:
        raise ObservationError('U02:inverted_axis')
    mid = np.interp(y, [nose[1], mouth[1]], [nose[0], mouth[0]])
    own = np.stack([x < mid, x >= mid])
    protect = own & (guarded | (np.abs(x - mid) < 2)) & ~hidden
    ignore = own & hidden
    scores, reasons = [], []
    for side in range(2):
        visible = own[side] & ~(protect[side] | ignore[side])
        score, reason = _visibility_106(side, marks, anchors[side], visible, labels, points, width, scale)
        if reason:
            ignore[side] |= visible
        scores.append(score)
        reasons.append(reason)

    cues = []
    if abs(marks[54, 0] - marks[[74, 83], 0].mean()) * scale > 0.10 * width:
        cues.append('oblique')
    if any(reason.startswith('U04:') for reason in reasons):
        cues.append('occlusion')
    return Face(
        face_id=face_id, rgb=crop, anchors_xy=anchors.astype(np.float32),
        side_mask=own, protect=protect, ignore=ignore, native_face_width=width,
        native_px_per_roi_px=scale, confidence=tuple(scores), reasons=tuple(reasons),
        cues=tuple(cues), native_to_roi=forward, roi_to_native=inverse,
        native_anchors_xy=native, landmarks_xy=points.astype(np.float32), labels=labels,
    )


def _frame_194(points: np.ndarray):
    eye_l = points[18:26].mean(axis=0)
    eye_r = points[36:44].mean(axis=0)
    axis = eye_r - eye_l
    eye_gap = float(np.linalg.norm(axis))
    if eye_gap < 12.0 or axis[0] < 0.70 * eye_gap:
        raise ObservationError('U02:eye_orientation')
    ux, uy = axis / eye_gap
    axes = np.array([[ux, uy], [-uy, ux]], dtype=np.float64)
    aligned = points @ axes.T

    jaw = aligned[109:142]
    width = float(np.ptp(jaw[:, 0]))
    if width < 64.0 or not 0.12 * width < eye_gap < 0.70 * width:
        raise ObservationError('U02:face_scale')

    nose_tip = aligned[57]
    lip_mid = aligned[98]
    chin = aligned[125]
    ala_l, ala_r = aligned[63], aligned[70]
    mouth_l, mouth_r = aligned[73], aligned[83]
    eye_mid_y = 0.5 * (aligned[18:26, 1].mean() + aligned[36:44, 1].mean())
    if (aligned[109, 0] >= aligned[141, 0] or ala_l[0] >= ala_r[0] or mouth_l[0] >= mouth_r[0]
            or not (eye_mid_y < nose_tip[1] < lip_mid[1] < chin[1])):
        raise ObservationError('U02:landmark_order')

    anchors = np.array([[ala_l, mouth_l], [ala_r, mouth_r]], dtype=np.float64)
    anchors[:, :, 0] += width * np.array([[-0.025, -0.04], [0.025, 0.04]])
    anchors[:, 1, 1] += 0.015 * width
    center = anchors.mean(axis=(0, 1))
    span = max(0.78 * width, 2.0 * float(np.abs(anchors - center).max()) + 0.18 * width)
    scale = float(span / _SIZE)
    matrix = np.column_stack((axes / scale, (_SIZE - 1) / 2.0 - center / scale))
    native = anchors @ axes
    roi_anchors = native @ matrix[:, :2].T + matrix[:, 2]
    return width, scale, matrix, native, roi_anchors


def _rasterize_labels_194(h: int, w: int, points: np.ndarray) -> np.ndarray:
    labels = np.zeros((h, w), dtype=np.uint8)
    face_pts = np.vstack((points[109:142], points[0:18], points[142:164]))
    hull = cv2.convexHull(np.rint(face_pts).astype(np.int32))
    cv2.fillConvexPoly(labels, hull, 1)
    for cls_id, pts in (
        (2, points[0:9]),
        (3, points[9:18]),
        (4, points[18:36]),
        (5, points[36:54]),
        (6, points[_NOSE_RING_194]),
        (7, points[73:95]),
    ):
        poly = cv2.convexHull(np.rint(pts).astype(np.int32))
        cv2.fillConvexPoly(labels, poly, cls_id)
    return labels


def _visibility_194(side: int, marks: np.ndarray, chord: np.ndarray,
                    skin: np.ndarray, width: float, scale: float):
    ala = marks[63] if side == 0 else marks[70]
    a, b = chord
    if b[1] - a[1] < 0.025 * width / scale or float(np.linalg.norm(b - a)) * scale < 14.0:
        return 0.0, 'U02:short_or_inverted_profile'
    direction = 2 * side - 1
    jaw = marks[109:126] if side == 0 else marks[125:142]
    clearance = (jaw[:, 0] - ala[0]) * direction
    band = np.abs(jaw[:, 1] - ala[1]) < 0.10 * width / scale
    if not band.any() or float(clearance[band].max()) < 0.085 * width / scale:
        return 0.0, 'U04:far_side_contour'
    line = np.linspace(a, b, 21)[2:-2]
    xs = line[:, :1] + direction * (width / scale) * np.linspace(0.0, 0.045, 7)
    ys = np.broadcast_to(line[:, 1:], xs.shape)
    observed = cv2.remap(skin.astype(np.uint8), xs.astype(np.float32), ys.astype(np.float32),
                         cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    score = float((observed.sum(axis=1) >= 5).mean())
    return score, '' if score >= 0.75 else 'U04:insufficient_skin_clearance'


def observe_lm194(rgb: np.ndarray, lm194: np.ndarray, *, face_id: str) -> Face:
    """Observe a portrait using 194-point facial landmarks."""
    rgb = np.asarray(rgb)
    points = np.asarray(lm194, dtype=np.float64)
    if (not face_id or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or min(rgb.shape[:2]) < 64 or points.shape != (194, 2) or not np.isfinite(points).all()):
        raise ObservationError('U10:invalid_lm194_contract')
    h, w = rgb.shape[:2]
    if (points < -0.1 * max(w, h)).any() or (points[:, 0] > 1.1 * w).any() or (points[:, 1] > 1.1 * h).any():
        raise ObservationError('U02:landmarks_out_of_frame')

    width, scale, forward, native, anchors = _frame_194(points)
    labels = _rasterize_labels_194(h, w, points)
    inverse = cv2.invertAffineTransform(forward)
    marks = points @ forward[:, :2].T + forward[:, 2]

    crop, hidden, guarded, x, y = _sample(rgb, labels, inverse, None)
    nose, mouth = anchors.mean(axis=0)
    if mouth[1] <= nose[1]:
        raise ObservationError('U02:inverted_axis')
    mid = np.interp(y, [nose[1], mouth[1]], [nose[0], mouth[0]])
    own = np.stack([x < mid, x >= mid])
    protect = own & (guarded | (np.abs(x - mid) < 2)) & ~hidden
    ignore = own & hidden

    scores, reasons = [], []
    for side in range(2):
        visible = own[side] & ~(protect[side] | ignore[side])
        score, reason = _visibility_194(side, marks, anchors[side], visible, width, scale)
        if reason:
            ignore[side] |= visible
        scores.append(score)
        reasons.append(reason)

    eye_cx = 0.5 * (marks[18:26, 0].mean() + marks[36:44, 0].mean())
    cues = []
    if abs(marks[57, 0] - eye_cx) * scale > 0.10 * width:
        cues.append('oblique')
    if any(r.startswith('U04:') for r in reasons):
        cues.append('occlusion')

    lm106 = np.zeros((106, 2), dtype=np.float32)
    lm106[0:33] = points[109:142]
    lm106[54] = points[57]
    lm106[57] = points[63]
    lm106[63] = points[70]
    lm106[74] = points[18:26].mean(axis=0)
    lm106[83] = points[36:44].mean(axis=0)
    lm106[84] = points[73]
    lm106[90] = points[83]
    lm106[98] = points[98]

    return Face(
        face_id=face_id, rgb=crop, anchors_xy=anchors.astype(np.float32),
        side_mask=own, protect=protect, ignore=ignore, native_face_width=width,
        native_px_per_roi_px=scale, confidence=tuple(scores), reasons=tuple(reasons),
        cues=tuple(cues), native_to_roi=forward, roi_to_native=inverse,
        native_anchors_xy=native, landmarks_xy=lm106, labels=labels,
    )


_MP_OVAL = np.array([
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
], dtype=np.int64)
_MP_JAW_L = np.array([234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152], dtype=np.int64)
_MP_JAW_R = np.array([152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454], dtype=np.int64)
_MP_BROW_L = np.array([70, 63, 105, 66, 107, 55, 65, 52, 53, 46], dtype=np.int64)
_MP_BROW_R = np.array([300, 293, 334, 296, 336, 285, 295, 282, 283, 276], dtype=np.int64)
_MP_EYE_L = np.array([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], dtype=np.int64)
_MP_EYE_R = np.array([362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382], dtype=np.int64)
_MP_NOSE = np.array([168, 6, 197, 5, 4, 1, 2, 98, 64, 49, 129, 209, 437, 358, 279, 294, 327], dtype=np.int64)
_MP_LIPS = np.array([61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146], dtype=np.int64)


def observe_mp478(rgb: np.ndarray, mp_pts: np.ndarray, *, face_id: str) -> Face:
    """Observe a portrait using open-source MediaPipe 468 or 478 facial landmarks."""
    rgb = np.asarray(rgb)
    points = np.asarray(mp_pts, dtype=np.float64)
    if (not face_id or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
            or min(rgb.shape[:2]) < 64 or points.ndim != 2 or points.shape[0] not in (468, 478)
            or points.shape[1] != 2 or not np.isfinite(points).all()):
        raise ObservationError('U10:invalid_mp478_contract')
    h, w = rgb.shape[:2]
    if (points < -0.1 * max(w, h)).any() or (points[:, 0] > 1.1 * w).any() or (points[:, 1] > 1.1 * h).any():
        raise ObservationError('U02:landmarks_out_of_frame')

    eye_l = points[468] if points.shape[0] >= 478 else points[[33, 133, 159, 145]].mean(axis=0)
    eye_r = points[473] if points.shape[0] >= 478 else points[[362, 263, 386, 374]].mean(axis=0)
    axis = eye_r - eye_l
    eye_gap = float(np.linalg.norm(axis))
    if eye_gap < 12.0 or axis[0] < 0.70 * eye_gap:
        raise ObservationError('U02:eye_orientation')
    ux, uy = axis / eye_gap
    axes = np.array([[ux, uy], [-uy, ux]], dtype=np.float64)
    aligned = points @ axes.T

    width = float(np.ptp(aligned[_MP_OVAL, 0]))
    if width < 64.0 or not 0.12 * width < eye_gap < 0.70 * width:
        raise ObservationError('U02:face_scale')
    ala_l, ala_r = aligned[98], aligned[327]
    mouth_l, mouth_r = aligned[61], aligned[291]
    eye_mid_y = 0.5 * (float((eye_l @ axes.T)[1]) + float((eye_r @ axes.T)[1]))
    if (aligned[234, 0] >= aligned[454, 0] or ala_l[0] >= ala_r[0] or mouth_l[0] >= mouth_r[0]
            or not (eye_mid_y < aligned[1, 1] < aligned[14, 1] < aligned[152, 1])):
        raise ObservationError('U02:landmark_order')

    anchors = np.array([[ala_l, mouth_l], [ala_r, mouth_r]], dtype=np.float64)
    anchors[:, :, 0] += width * np.array([[-0.025, -0.04], [0.025, 0.04]])
    anchors[:, 1, 1] += 0.015 * width
    center = anchors.mean(axis=(0, 1))
    span = max(0.78 * width, 2.0 * float(np.abs(anchors - center).max()) + 0.18 * width)
    scale = float(span / _SIZE)
    forward = np.column_stack((axes / scale, (_SIZE - 1) / 2.0 - center / scale))
    native = anchors @ axes
    roi_anchors = native @ forward[:, :2].T + forward[:, 2]

    labels = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(labels, cv2.convexHull(np.rint(points[_MP_OVAL]).astype(np.int32)), 1)
    for cls_id, idx_arr in (
        (2, _MP_BROW_L),
        (3, _MP_BROW_R),
        (4, _MP_EYE_L),
        (5, _MP_EYE_R),
        (6, _MP_NOSE),
        (7, _MP_LIPS),
    ):
        cv2.fillConvexPoly(labels, cv2.convexHull(np.rint(points[idx_arr]).astype(np.int32)), cls_id)

    inverse = cv2.invertAffineTransform(forward)
    marks = points @ forward[:, :2].T + forward[:, 2]
    crop, hidden, guarded, x, y = _sample(rgb, labels, inverse, None)
    nose_m, mouth_m = roi_anchors.mean(axis=0)
    if mouth_m[1] <= nose_m[1]:
        raise ObservationError('U02:inverted_axis')
    mid = np.interp(y, [nose_m[1], mouth_m[1]], [nose_m[0], mouth_m[0]])
    own = np.stack([x < mid, x >= mid])
    protect = own & (guarded | (np.abs(x - mid) < 2)) & ~hidden
    ignore = own & hidden

    scores, reasons = [], []
    for side in range(2):
        visible = own[side] & ~(protect[side] | ignore[side])
        ala = marks[98] if side == 0 else marks[327]
        a, b = roi_anchors[side]
        if b[1] - a[1] < 0.025 * width / scale or float(np.linalg.norm(b - a)) * scale < 14.0:
            score, reason = 0.0, 'U02:short_or_inverted_profile'
        else:
            direction = 2 * side - 1
            jaw = marks[_MP_JAW_L if side == 0 else _MP_JAW_R]
            clearance = (jaw[:, 0] - ala[0]) * direction
            band = np.abs(jaw[:, 1] - ala[1]) < 0.10 * width / scale
            if not band.any() or float(clearance[band].max()) < 0.085 * width / scale:
                score, reason = 0.0, 'U04:far_side_contour'
            else:
                line = np.linspace(a, b, 21)[2:-2]
                xs = line[:, :1] + direction * (width / scale) * np.linspace(0.0, 0.045, 7)
                ys = np.broadcast_to(line[:, 1:], xs.shape)
                observed = cv2.remap(visible.astype(np.uint8), xs.astype(np.float32), ys.astype(np.float32),
                                     cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                score = float((observed.sum(axis=1) >= 5).mean())
                reason = '' if score >= 0.75 else 'U04:insufficient_skin_clearance'
        if reason:
            ignore[side] |= visible
        scores.append(score)
        reasons.append(reason)

    eye_cx = 0.5 * (float((eye_l @ forward[:, :2].T + forward[:, 2])[0])
                    + float((eye_r @ forward[:, :2].T + forward[:, 2])[0]))
    cues = []
    if abs(marks[1, 0] - eye_cx) * scale > 0.10 * width:
        cues.append('oblique')
    if any(r.startswith('U04:') for r in reasons):
        cues.append('occlusion')

    lm106 = np.zeros((106, 2), dtype=np.float32)
    lm106[54] = points[1]
    lm106[57] = points[98]
    lm106[63] = points[327]
    lm106[74] = eye_l
    lm106[83] = eye_r
    lm106[84] = points[61]
    lm106[90] = points[291]
    lm106[98] = points[14]

    return Face(
        face_id=face_id, rgb=crop, anchors_xy=roi_anchors.astype(np.float32),
        side_mask=own, protect=protect, ignore=ignore, native_face_width=width,
        native_px_per_roi_px=scale, confidence=tuple(scores), reasons=tuple(reasons),
        cues=tuple(cues), native_to_roi=forward, roi_to_native=inverse,
        native_anchors_xy=native, landmarks_xy=lm106, labels=labels,
    )
