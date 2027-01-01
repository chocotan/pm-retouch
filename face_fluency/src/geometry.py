"""Canonical 142/194-point alignment, contour mask rasterization, roughness scoring, and flow warp helpers.

All alignment, 45-point contour ring rasterization, and half-canvas backward-warp
conventions match `rust/pm-ai/src/face_flow.rs` and `ml/eval/unified/vision.py`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

EXPECTED_TEMPLATE_SHA256 = "b35c16b1bc6a6555553f6c59e24796d38700f81054f235de8970c299bd4a7d49"

# Left and right 23-point outer contour chains (top-down from forehead temple to chin tip P125),
# matching the exact 45-point ring `P159..164 + P109..147` in `rust/pm-ai/src/face_flow.rs`.
LEFT_CHAIN_IDX = np.array(
    [159, 160, 161, 162, 163, 164, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125],
    dtype=np.int64,
)
RIGHT_CHAIN_IDX = np.array(
    [147, 146, 145, 144, 143, 142, 141, 140, 139, 138, 137, 136, 135, 134, 133, 132, 131, 130, 129, 128, 127, 126, 125],
    dtype=np.int64,
)

# Inner facial anchors pinned during LLW deformation (brows, eyes, nose, mouth, top forehead, midline)
INNER_ANCHOR_IDX = np.array(
    list(range(0, 109)) + list(range(149, 158)) + list(range(190, 194)),
    dtype=np.int64,
)

# Four anatomical contour zones indexed along each 23-pt chain (0=top temple .. 22=chin tip)
CONTOUR_ZONES: dict[str, tuple[int, int]] = {
    "temple": (2, 7),     # P161..164, P109..110 / P145..142, P141..140
    "zygoma": (6, 11),    # P109..114 / P141..136
    "cheek": (10, 15),    # P113..118 / P137..132
    "jaw": (13, 20),      # P116..123 / P134..127
}


def load_template_194(tpl_path: Path) -> np.ndarray:
    """Load and SHA-256 verify `face_fluency_flow.template.bin` -> float32 (194, 2)."""
    raw = tpl_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if len(raw) != 194 * 8 or digest != EXPECTED_TEMPLATE_SHA256:
        raise ValueError(f"Template mismatch at {tpl_path}: bytes={len(raw)} sha={digest}")
    return np.frombuffer(raw, "<f4").reshape(194, 2).copy()


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Closed-form 2x3 float64 Umeyama similarity matrix mapping `src -> dst`."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    pm = src.mean(axis=0)
    qm = dst.mean(axis=0)
    sc = src - pm
    dc = dst - qm
    var = float(np.sum(sc * sc))
    if var < 1e-12:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    a = float(np.sum(sc[:, 0] * dc[:, 0] + sc[:, 1] * dc[:, 1])) / var
    b = float(np.sum(sc[:, 0] * dc[:, 1] - sc[:, 1] * dc[:, 0])) / var
    tx = qm[0] - a * pm[0] + b * pm[1]
    ty = qm[1] - b * pm[0] - a * pm[1]
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)


def align_matrix_for_lm194(lm194: np.ndarray, tpl194: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute exact 142/194-pt similarity transform matching `rust/pm-ai/src/face_flow.rs`."""
    left = float(np.linalg.norm(lm194[109] - lm194[54]))
    right = float(np.linalg.norm(lm194[141] - lm194[54]))
    n_pts = 142 if (0.33 * right <= left <= 3.0 * right) else 194
    m = fit_similarity(lm194[:n_pts], tpl194[:n_pts])
    return m, n_pts


def transform_points(pts: np.ndarray, m_2x3: np.ndarray) -> np.ndarray:
    """Apply 2x3 affine matrix to `(N, 2)` points."""
    pts = np.asarray(pts, dtype=np.float64)
    return (pts @ m_2x3[:, :2].T + m_2x3[:, 2]).astype(np.float32)


def rasterize_contour_band_512(lm194_512: np.ndarray) -> np.ndarray:
    """Rasterize the 45-point contour ring (`P159..164` + `P109..147`, r=26, t=26) on 512x512."""
    contour = np.vstack((lm194_512[159:165], lm194_512[109:148])).astype(np.float32)
    centers = np.rint(contour).astype(np.int32)
    band = np.zeros((512, 512), dtype=np.float32)
    for cx, cy in centers:
        cv2.circle(band, (int(cx), int(cy)), 26, 1.0, 26, cv2.LINE_8)
    return band


def build_contour_mask_512(
    lm194_512: np.ndarray,
    fg_512: np.ndarray,
    *,
    feather_sigma: float = 1.5,
) -> np.ndarray:
    """Combine 45-pt contour ring with foreground mask and apply sigma=1.5 feathering."""
    band = rasterize_contour_band_512(lm194_512)
    mask = np.clip(band * np.clip(fg_512.astype(np.float32), 0.0, 1.0), 0.0, 1.0)
    if feather_sigma > 0.0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=feather_sigma, borderType=cv2.BORDER_CONSTANT)
        mask = np.clip(mask, 0.0, 1.0)
    return mask.astype(np.float32)


def compute_pose_and_roughness(lm194_512: np.ndarray) -> dict[str, float]:
    """Compute pose metrics and teacher-free geometric contour roughness in 512px canonical space.

    Roughness measures local bending energy (discrete second differences) and inward concavity
    along the visible temple-zygoma-cheek-jaw contour chains (indices 2..20 on each side).
    """
    pts = np.asarray(lm194_512, dtype=np.float64)
    le = pts[35]  # left pupil
    re = pts[53]  # right pupil
    eye_vec = re - le
    iod = float(np.linalg.norm(eye_vec))
    roll_deg = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))

    d_left = float(np.linalg.norm(pts[109] - pts[54]))
    d_right = float(np.linalg.norm(pts[141] - pts[54]))
    yaw_ratio = d_left / max(d_right, 1e-6)

    def _chain_metrics(chain_idx: np.ndarray, outward_sign: float) -> tuple[float, float]:
        c = pts[chain_idx]  # (23, 2) top-down
        # Focus on temple -> lower jaw [2..20]
        sub = c[2:21]
        # Second-order bending energy normalized by chord length
        seg = np.linalg.norm(np.diff(sub, axis=0), axis=1).clip(min=1e-4)
        ds = 0.5 * (seg[:-1] + seg[1:])
        d2 = sub[2:] - 2.0 * sub[1:-1] + sub[:-2]
        curvature = np.linalg.norm(d2, axis=1) / (ds ** 1.2 + 1e-6)

        # Signed concavity relative to local chord neighbors:
        # tangent top->down t = sub[2:] - sub[:-2]; outward normal n_out = (-outward_sign * ty, outward_sign * tx)
        # Check: for left side (outward_sign=-1), t ≈ (0, +1) -> n_out = (-1, 0) = viewer-left (outward)!
        # For right side (outward_sign=+1), t ≈ (0, +1) -> n_out = (+1, 0) = viewer-right (outward)!
        # Signed concavity relative to local chord neighbors:
        # Left (outward_sign = -1): n_out = [-ty, +tx] (viewer-left = outward)
        # Right (outward_sign = +1): n_out = [+ty, -tx] (viewer-right = outward)
        tang = sub[2:] - sub[:-2]
        tlen = np.linalg.norm(tang, axis=1, keepdims=True).clip(min=1e-6)
        tu = tang / tlen
        n_out = np.stack([outward_sign * tu[:, 1], -outward_sign * tu[:, 0]], axis=1)
        mid = 0.5 * (sub[:-2] + sub[2:])
        dev_out = np.sum((sub[1:-1] - mid) * n_out, axis=1)  # <0 means inward dip / hollow
        inward_dip = np.maximum(-dev_out, 0.0)
        rough = float(np.mean(curvature) * 18.0 + np.percentile(inward_dip, 85) * 0.45)
        max_dip = float(inward_dip.max())
        return rough, max_dip

    r_l, dip_l = _chain_metrics(LEFT_CHAIN_IDX, -1.0)
    r_r, dip_r = _chain_metrics(RIGHT_CHAIN_IDX, +1.0)
    # Weight visible side higher when head is turned
    w_l = min(1.0, max(0.25, yaw_ratio))
    w_r = min(1.0, max(0.25, 1.0 / max(yaw_ratio, 1e-6)))
    roughness = (w_l * r_l + w_r * r_r) / (w_l + w_r)
    return {
        "iod": round(iod, 3),
        "roll_deg": round(roll_deg, 3),
        "yaw_ratio": round(yaw_ratio, 4),
        "roughness": round(float(roughness), 4),
        "left_rough": round(r_l, 4),
        "right_rough": round(r_r, 4),
        "max_inward_dip_px": round(max(dip_l, dip_r), 4),
    }


def backward_warp_half_canvas(
    img: np.ndarray,
    flow_norm_2hw: np.ndarray,
    *,
    sign: float = +1.0,
    scale: float = 1.0,
    border_mode: int = cv2.BORDER_REFLECT_101,
) -> np.ndarray:
    """Backward-warp `img` using half-canvas normalized displacement (`1.0 = 0.5 * W`)."""
    h, w = img.shape[:2]
    fx = cv2.resize(flow_norm_2hw[0].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    fy = cv2.resize(flow_norm_2hw[1].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = (gx + sign * fx * (0.5 * float(w)) * scale).astype(np.float32)
    map_y = (gy + sign * fy * (0.5 * float(h)) * scale).astype(np.float32)
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=border_mode)


def jacobian_min_and_folds(flow_norm_2hw: np.ndarray) -> tuple[float, int]:
    """Compute minimum Jacobian corner determinant and folded pixel count (px512 units)."""
    w = float(flow_norm_2hw.shape[2])
    d = flow_norm_2hw.astype(np.float32) * (0.5 * w)
    dx = np.diff(d, axis=2)
    dy = np.diff(d, axis=1)
    min_corner = np.minimum.reduce(
        [
            (1.0 + u[0]) * (1.0 + v[1]) - u[1] * v[0]
            for u in (dx[:, :-1, :], dx[:, 1:, :])
            for v in (dy[:, :, :-1], dy[:, :, 1:])
        ]
    )
    return float(min_corner.min()), int((min_corner <= 0.0).sum())


def compute_face_fg_prob_512(face_parser_sess, rgb_512: np.ndarray) -> np.ndarray:
    """Run PixelMaster `face_parser.onnx` strictly softmaxing `logits[:22]` ONLY."""
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 3, 1, 1)
    x = (rgb_512.astype(np.float32).transpose(2, 0, 1)[None] - mean) / std
    logits = face_parser_sess.run(None, {face_parser_sess.get_inputs()[0].name: np.ascontiguousarray(x)})[0][0]
    prim = logits[:22].astype(np.float32)
    prim -= prim.max(axis=0, keepdims=True)
    exp = np.exp(prim)
    probs22 = exp / np.maximum(exp.sum(axis=0, keepdims=True), 1e-12)
    hand_raw = np.clip(float(0) if logits.shape[0] <= 25 else logits[25].astype(np.float32), -40.0, 40.0)
    p_hand = 1.0 / (1.0 + np.exp(-hand_raw)) if logits.shape[0] > 25 else 0.0
    # Exclude background (0), cloth (18), and auxiliary hand/other skin (25)
    fg = np.clip((1.0 - probs22[0]) * (1.0 - probs22[18]) * (1.0 - p_hand), 0.0, 1.0)
    return fg.astype(np.float32)
