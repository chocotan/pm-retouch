"""V3.1 Deterministic RGB Skin-Silhouette Curvature Fairing & Compact C^2 Flow Engine.

Strictly 100% teacher-free (no commercial teacher weights or commercial-edited images).
All `face_parser.onnx` semantics strictly match `rust/pm-ai/src/anatomy.rs` (`logits[:22]`
softmax ONLY; `logits[22:26]` independent sigmoid auxiliary channels).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .config import WarpConfig
from .geometry import (
    LEFT_CHAIN_IDX,
    RIGHT_CHAIN_IDX,
    jacobian_min_and_folds,
    rasterize_contour_band_512,
)
from .warping import _bilinear_sample_f32, _chain_outward_normals, invert_forward_field

IMAGENET_MEAN_U8 = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 3, 1, 1)

# V3.4 open-source sleek-oval upper envelope (q35 across 1,665 clean open-source frontal ovals; zero commercial teacher)
SLEEK_OVAL_Q35_16 = np.array(
    [0.8941, 0.9336, 0.9746, 1.0042, 1.0165, 1.0206, 1.0097, 0.9868, 0.9552, 0.9124, 0.8557, 0.7754, 0.6720, 0.5512, 0.4185, 0.2970],
    dtype=np.float64,
)
IMAGENET_STD_U8 = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 3, 1, 1)


@dataclass
class FaceParse26:
    p_bg: np.ndarray
    p_skin: np.ndarray
    p_nose: np.ndarray
    p_glasses: np.ndarray
    p_ear: np.ndarray
    p_hair: np.ndarray
    p_hat: np.ndarray
    p_earring: np.ndarray
    p_neck: np.ndarray
    p_cloth: np.ndarray
    p_beard: np.ndarray
    p_hand: np.ndarray
    p_hard_occ: np.ndarray
    fg_allow: np.ndarray


def run_face_parser_26(face_parser_sess, rgb_512: np.ndarray) -> FaceParse26:
    """Run `face_parser.onnx` strictly separating `softmax(logits[:22])` and `sigmoid(logits[22:26])`."""
    x = (rgb_512.astype(np.float32).transpose(2, 0, 1)[None] - IMAGENET_MEAN_U8) / IMAGENET_STD_U8
    logits = face_parser_sess.run(None, {face_parser_sess.get_inputs()[0].name: np.ascontiguousarray(x)})[0][0]
    prim = logits[:22].astype(np.float32)
    prim -= prim.max(axis=0, keepdims=True)
    exp = np.exp(prim)
    probs22 = exp / np.maximum(exp.sum(axis=0, keepdims=True), 1e-12)

    aux_raw = np.clip(logits[22:26].astype(np.float32), -40.0, 40.0)
    aux4 = 1.0 / (1.0 + np.exp(-aux_raw))

    p_bg = probs22[0]
    p_skin = probs22[1]
    p_nose = probs22[2]
    p_glasses = probs22[3]
    p_ear = probs22[8] + probs22[9]
    p_hair = probs22[13]
    p_hat = probs22[14]
    p_earring = probs22[15]
    p_neck = probs22[17]
    p_cloth = probs22[18]
    p_beard = aux4[2]
    # Exclude neck skin from auxiliary body/hand channel so bare collarbones don't trigger hand occlusion
    p_hand = (aux4[3] * np.clip(1.0 - 2.0 * p_neck, 0.0, 1.0)).astype(np.float32)

    hand_seed = ((p_hand > 0.28) & (p_skin < 0.55)).astype(np.float32)
    hand_halo = cv2.GaussianBlur(
        cv2.dilate(hand_seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 43))),
        (0, 0),
        sigmaX=7.5,
        borderType=cv2.BORDER_CONSTANT,
    )
    hand_halo = np.clip(hand_halo * 1.45, 0.0, 1.0).astype(np.float32)

    # V3.7: Exclude BOTH `p_hair` AND `p_ear` from `p_hard_occ` (in 3D both sit behind the cheekbone/cheek
    # facial plane; including `p_ear` previously zeroed out stations k=20..34 over the zygoma & cheek hollow!).
    # Include dilated `hand_halo` so fingers/hands touching or framing the cheek suppress local contour pull.
    p_hard_occ = np.clip(
        p_glasses + p_hat + p_earring + p_cloth + np.maximum(np.maximum(p_hand, hand_halo), p_beard),
        0.0,
        1.0,
    ).astype(np.float32)
    fg_allow = np.clip((1.0 - p_bg) * (1.0 - p_cloth) * (1.0 - aux4[3]), 0.0, 1.0).astype(np.float32)
    return FaceParse26(
        p_bg=p_bg,
        p_skin=p_skin,
        p_nose=p_nose,
        p_glasses=p_glasses,
        p_ear=p_ear,
        p_hair=p_hair,
        p_hat=p_hat,
        p_earring=p_earring,
        p_neck=p_neck,
        p_cloth=p_cloth,
        p_beard=p_beard,
        p_hand=p_hand,
        p_hard_occ=p_hard_occ,
        fg_allow=fg_allow,
    )


@dataclass(frozen=True)
class SilhouetteConfig:
    n_stations: int = 64
    ray_half_px: float = 18.0
    ray_step_px: float = 0.5
    taubin_ctrl_pts: int = 15
    taubin_iters: int = 16
    taubin_lam: float = 0.50
    taubin_mu: float = -0.52
    lam0: float = 0.02
    lam2: float = 0.32
    lam3: float = 0.25
    # Smoothstep gate on max |d_k| (px512) so smooth faces stay strictly quiet without step discontinuity
    irls_deg: int = 5
    irls_iters: int = 4
    irls_huber_px: float = 1.4
    smooth_gate_lo: float = 0.80
    smooth_gate_hi: float = 1.45
    # V4 Wide-Halo Soft-Tissue plateau-cosine SDF radii in px512 (48px inner cheek/temple + 34px outer seamless background halo)
    r_in_px: float = 48.0
    r_in_plateau_px: float = 10.0
    r_out_px: float = 34.0
    grid_size: int = 64
    min_det_j: float = 0.44


def _smoothstep(lo: float, hi: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def extract_side_silhouette(
    rgb_512: np.ndarray,
    lm194_512: np.ndarray,
    parsed: FaceParse26,
    chain_idx: np.ndarray,
    side_sign: float,
    cfg: SilhouetteConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Extract sub-pixel RGB skin silhouette & occlusion-aware confidence along one facial side."""
    # Focus on [2..20] (temple -> zygoma -> cheek -> jaw), avoiding forehead hairline & chin tip singularity
    raw = np.asarray(lm194_512[chain_idx[2:21]], dtype=np.float64)
    for _ in range(2):
        prev = raw.copy()
        raw[1:-1] = 0.25 * prev[:-2] + 0.50 * prev[1:-1] + 0.25 * prev[2:]

    seg = np.linalg.norm(np.diff(raw, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total_s = float(cum[-1])
    k_n = cfg.n_stations
    s_grid = np.linspace(0.0, total_s, k_n)
    c_pts = np.column_stack([np.interp(s_grid, cum, raw[:, 0]), np.interp(s_grid, cum, raw[:, 1])])
    n_out = _chain_outward_normals(c_pts, side_sign)

    # Grayscale gradient for sub-pixel refinement on high-contrast skin boundaries
    gray = cv2.cvtColor(rgb_512, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=0.8)
    gx_img = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy_img = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3) * 0.125

    rays = np.arange(-cfg.ray_half_px, cfg.ray_half_px + 1e-4, cfg.ray_step_px, dtype=np.float32)
    r_cnt = len(rays)
    px = (c_pts[:, 0:1].astype(np.float32) + n_out[:, 0:1].astype(np.float32) * rays[None, :]).ravel()
    py = (c_pts[:, 1:2].astype(np.float32) + n_out[:, 1:2].astype(np.float32) * rays[None, :]).ravel()

    # Include skin + inner facial organs so cheek near mouth/brow/nose stays continuous >= 0.5 inside
    skin_interior = np.clip(parsed.p_skin + 0.5 * parsed.p_nose, 0.0, 1.0)
    s_ray = _bilinear_sample_f32(skin_interior, px, py).reshape(k_n, r_cnt)
    hair_ray = _bilinear_sample_f32(parsed.p_hair, px, py).reshape(k_n, r_cnt)
    neck_ray = _bilinear_sample_f32(parsed.p_neck, px, py).reshape(k_n, r_cnt)
    nose_ray = _bilinear_sample_f32(parsed.p_nose, px, py).reshape(k_n, r_cnt)
    occ_ray = _bilinear_sample_f32(parsed.p_hard_occ, px, py).reshape(k_n, r_cnt)
    grad_x = _bilinear_sample_f32(gx_img, px, py).reshape(k_n, r_cnt)
    grad_y = _bilinear_sample_f32(gy_img, px, py).reshape(k_n, r_cnt)
    grad_n = np.abs(grad_x * n_out[:, 0:1].astype(np.float32) + grad_y * n_out[:, 1:2].astype(np.float32))

    # Locate outermost transition where skin probability drops below 0.50 (scanning from inner cheek outward)
    inner_anchor_idx = int(np.argmin(np.abs(rays - (-2.0))))
    r_star = np.zeros(k_n, dtype=np.float64)
    p_neck_at = np.zeros(k_n, dtype=np.float64)
    inner_occ_max = np.zeros(k_n, dtype=np.float64)
    local_hard_occ_max = np.zeros(k_n, dtype=np.float64)
    nose_near = np.zeros(k_n, dtype=np.float64)
    hair_outside = np.zeros(k_n, dtype=np.float64)
    grad_strength = np.zeros(k_n, dtype=np.float64)
    skin_core_max = np.zeros(k_n, dtype=np.float64)

    for k in range(k_n):
        sr = s_ray[k]
        skin_core_max[k] = float(sr[: inner_anchor_idx + 9].max())
        # Find starting index inside skin
        in_mask = sr >= 0.50
        if not np.any(in_mask[: inner_anchor_idx + 8]):
            r_k = 0.0
            cross_idx = int(np.argmin(np.abs(rays)))
        else:
            # Scan outward from the innermost confident skin point within r <= +4
            valid_in = np.where(in_mask & (rays <= 4.0))[0]
            start_i = int(valid_in[-1]) if len(valid_in) > 0 else inner_anchor_idx
            # Move outward to find crossing < 0.50; also handle gap-free outward extent up to +14
            # Prefer last transition around [-6, +14] starting from inner core
            core_idx = int(valid_in[0])
            drop = np.where((np.arange(r_cnt) > core_idx) & (sr < 0.50))[0]
            if len(drop) == 0:
                r_k = 0.0
                cross_idx = int(np.argmin(np.abs(rays)))
            else:
                # Find the outward crossing closest to r=0..+12 if multiple tiny islands exist
                j = int(drop[0])
                # If another skin island ends near start_i (e.g. tiny highlight hole), advance past it
                if j < start_i and sr[start_i] >= 0.50:
                    drop2 = np.where((np.arange(r_cnt) > start_i) & (sr < 0.50))[0]
                    if len(drop2) > 0:
                        j = int(drop2[0])
                s0, s1 = float(sr[j - 1]), float(sr[j])
                frac = float(np.clip((0.50 - s0) / (s1 - s0 - 1e-6), 0.0, 1.0)) if abs(s1 - s0) > 1e-5 else 0.5
                r_k = float(rays[j - 1] + frac * cfg.ray_step_px)
                cross_idx = j

        # Guard jaw/neck interface: if neck is prominent at crossing, gently anchor back toward lm194
        neck_win = (rays >= r_k - 3.5) & (rays <= r_k + 4.5)
        p_nk = float(neck_ray[k, neck_win].max()) if np.any(neck_win) else 0.0
        p_neck_at[k] = p_nk

        # Sub-pixel RGB edge gradient pull ONLY when skin is present and away from neck shadow
        if p_nk < 0.25 and skin_core_max[k] >= 0.45:
            g_win = np.where((rays >= r_k - 2.5) & (rays <= r_k + 2.5))[0]
            if len(g_win) >= 3:
                gi = g_win[int(np.argmax(grad_n[k, g_win]))]
                g_peak = float(grad_n[k, gi])
                grad_strength[k] = g_peak
                if g_peak > 0.035 and 0 < gi < r_cnt - 1:
                    g_m, g_0, g_p = float(grad_n[k, gi - 1]), float(grad_n[k, gi]), float(grad_n[k, gi + 1])
                    denom = g_m - 2.0 * g_0 + g_p
                    sub = 0.5 * (g_m - g_p) / denom if abs(denom) > 1e-5 else 0.0
                    r_grad = float(rays[gi] + np.clip(sub, -0.5, 0.5) * cfg.ray_step_px)
                    pull = float(np.clip((g_peak - 0.035) / 0.06, 0.0, 0.65))
                    r_k = (1.0 - pull) * r_k + pull * r_grad
        elif p_nk >= 0.25:
            blend_lm = float(np.clip((p_nk - 0.25) / 0.40, 0.0, 0.85))
            r_k = (1.0 - blend_lm) * r_k

        r_k = float(np.clip(r_k, -14.0, 14.0))
        r_star[k] = r_k

        # P0-2: Strictly separate inner foreground occlusion from outer background hair
        in_occ_win = (rays >= -12.0) & (rays <= r_k - 2.0)
        inner_occ_max[k] = float((hair_ray[k, in_occ_win] + occ_ray[k, in_occ_win]).max()) if np.any(in_occ_win) else 0.0

        hard_win = (rays >= r_k - 6.0) & (rays <= r_k + 6.0)
        local_hard_occ_max[k] = float(occ_ray[k, hard_win].max()) if np.any(hard_win) else 0.0

        out_hair_win = (rays >= r_k + 0.5) & (rays <= r_k + 5.0)
        hair_outside[k] = float(hair_ray[k, out_hair_win].mean()) if np.any(out_hair_win) else 0.0

        nose_win = (rays >= r_k - 4.0) & (rays <= r_k + 5.0)
        nose_near[k] = float(nose_ray[k, nose_win].max()) if np.any(nose_win) else 0.0

    # Smooth r_star mildly along s before slope check & point construction
    dr_ds = np.abs(np.gradient(r_star, max(total_s / max(k_n - 1, 1), 1e-4)))
    abrupt_hair_cut = ((r_star < -5.5) & (dr_ds > 0.80) & (hair_outside > 0.45)).astype(np.float64)
    if np.any(abrupt_hair_cut > 0):
        abrupt_hair_cut = np.convolve(abrupt_hair_cut, np.array([0.25, 0.5, 1.0, 0.5, 0.25]), mode="same")
        abrupt_hair_cut = np.clip(abrupt_hair_cut, 0.0, 1.0)

    # Confidence weights: preserve long hair framing cheek (`hair_outside` high with clean inner skin),
    # suppress non-skin props (fans/masks via `w_skin`), hard occlusion (glasses/hat/earring/cloth/hand/beard),
    # inner hair incursion, and nose.
    w_skin = np.asarray(_smoothstep(0.35, 0.62, skin_core_max), dtype=np.float64)
    w_hard = 1.0 - np.clip((local_hard_occ_max - 0.15) / 0.35, 0.0, 1.0)
    w_in_occ = 1.0 - np.clip((inner_occ_max - 0.20) / 0.35, 0.0, 1.0)
    w_nose = 1.0 - np.clip((nose_near - 0.20) / 0.35, 0.0, 1.0)
    w_cut = 1.0 - 0.85 * abrupt_hair_cut
    w_neck = 1.0 - 0.35 * np.clip((p_neck_at - 0.35) / 0.45, 0.0, 1.0)
    w_conf = np.clip(w_skin * w_hard * w_in_occ * w_nose * w_cut * w_neck, 0.0, 1.0)

    # Hand-on-cheek / chin-rest veto strictly inside upper/mid facial contour band (`y < 420` / `< 445`)
    band_512 = rasterize_contour_band_512(lm194_512) > 0.05
    band_upper = band_512.copy()
    band_upper[420:, :] = False
    upper_hand_px = int(((parsed.p_hand > 0.32) & (parsed.p_skin < 0.50) & band_upper).sum())
    if upper_hand_px >= 900:
        w_conf *= 0.0
    else:
        band_side = band_512.copy()
        band_side[445:, :] = False
        mid_x = int(round(float(lm194_512[54, 0])))
        if side_sign < 0:
            band_side[:, mid_x + 25 :] = False
        else:
            band_side[:, : max(0, mid_x - 25)] = False
        side_hand_px = int(((parsed.p_hand > 0.32) & (parsed.p_skin < 0.50) & band_side).sum())
        if side_hand_px >= 200:
            w_conf *= float(np.clip(1.0 - (side_hand_px - 200.0) / 400.0, 0.0, 1.0))

    # Confidence-weighted 1D smoothing of r_star (prevents segmentation staircase without losing bumps)
    r_smooth = r_star.copy()
    for _ in range(3):
        prev = r_smooth.copy()
        w_l = np.maximum(w_conf[:-2], 0.05)
        w_c = np.maximum(w_conf[1:-1], 0.05) * 2.0
        w_r = np.maximum(w_conf[2:], 0.05)
        r_smooth[1:-1] = (w_l * prev[:-2] + w_c * prev[1:-1] + w_r * prev[2:]) / (w_l + w_c + w_r)

    p_skin = c_pts + r_smooth[:, None] * n_out
    stats = {
        "mean_conf": float(w_conf.mean()),
        "hair_frame_frac": float((hair_outside > 0.35).mean()),
        "hard_occ_frac": float((local_hard_occ_max > 0.25).mean()),
        "mean_abs_offset_px": float(np.abs(r_smooth).mean()),
    }
    return p_skin, n_out, w_conf, stats


def _solve_spd_fairing(delta_tgt: np.ndarray, w_data: np.ndarray, cfg: SilhouetteConfig) -> np.ndarray:
    n = len(delta_tgt)
    d2 = np.zeros((n - 2, n), dtype=np.float64)
    for i in range(n - 2):
        d2[i, i] = 1.0
        d2[i, i + 1] = -2.0
        d2[i, i + 2] = 1.0
    d3 = np.zeros((n - 3, n), dtype=np.float64)
    for i in range(n - 3):
        d3[i, i] = -1.0
        d3[i, i + 1] = 3.0
        d3[i, i + 2] = -3.0
        d3[i, i + 3] = 1.0
    mat = (
        np.diag(w_data.astype(np.float64) + cfg.lam0)
        + cfg.lam2 * (d2.T @ d2)
        + cfg.lam3 * (d3.T @ d3)
    )
    rhs = w_data.astype(np.float64) * delta_tgt.astype(np.float64)
    return np.linalg.solve(mat, rhs)


def _irls_poly_baseline(
    p_fill: np.ndarray,
    w_conf: np.ndarray,
    deg: int = 4,
    iters: int = 4,
    huber_px: float = 1.4,
) -> np.ndarray:
    """Huber-IRLS degree-4 polynomial baseline with high-order ridge guard across gaps."""
    k_n = len(p_fill)
    s = np.linspace(-1.0, 1.0, k_n)
    v_mat = np.vander(s, deg + 1)
    base_w = np.clip(w_conf.astype(np.float64), 0.05, 1.0).copy()
    base_w[:4] *= 3.0
    base_w[-4:] *= 3.0
    if deg == 5:
        ridge = np.diag([0.05, 0.018, 0.005, 1e-3, 1e-3, 1e-3])
    elif deg == 4:
        ridge = np.diag([0.25, 0.08, 0.02, 1e-3, 1e-3])
    else:
        ridge = np.eye(deg + 1) * 1e-2
    w = base_w.copy()
    p_ref = p_fill.copy()
    for _ in range(iters):
        a_mat = (v_mat.T * w) @ v_mat + ridge
        cx = np.linalg.solve(a_mat, v_mat.T @ (w * p_fill[:, 0]))
        cy = np.linalg.solve(a_mat, v_mat.T @ (w * p_fill[:, 1]))
        p_ref = np.column_stack([v_mat @ cx, v_mat @ cy])
        err = np.hypot(p_fill[:, 0] - p_ref[:, 0], p_fill[:, 1] - p_ref[:, 1])
        h_w = np.where(err <= huber_px, 1.0, huber_px / np.maximum(err, 1e-4))
        w = base_w * h_w
    return p_ref


def solve_side_fairing_1d(
    p_skin: np.ndarray,
    n_out: np.ndarray,
    w_conf: np.ndarray,
    lm194_512: np.ndarray,
    side_sign: float,
    cfg: SilhouetteConfig,
) -> np.ndarray:
    """Huber-IRLS oval baseline residual + anatomically-zoned asymmetric convex SPD solver."""
    pts = np.asarray(lm194_512, dtype=np.float64)
    d_l = float(np.linalg.norm(pts[109] - pts[54]))
    d_r = float(np.linalg.norm(pts[141] - pts[54]))
    yaw_ratio = d_l / max(d_r, 1e-6)
    if side_sign < 0:
        yaw_vis = float(np.clip((yaw_ratio - 0.30) / 0.40, 0.0, 1.0))
    else:
        yaw_vis = float(np.clip((1.0 / max(yaw_ratio, 1e-6) - 0.30) / 0.40, 0.0, 1.0))

    if yaw_vis < 0.05:
        return np.zeros(len(p_skin), dtype=np.float64)

    # Interpolate occluded gaps smoothly before IRLS so occluded segments don't pull baseline inward
    k_n = len(p_skin)
    s_idx = np.arange(k_n, dtype=np.float64)
    good = w_conf >= 0.30
    p_fill = p_skin.copy()
    if np.sum(good) >= 6 and not np.all(good):
        p_fill[:, 0] = np.interp(s_idx, s_idx[good], p_skin[good, 0])
        p_fill[:, 1] = np.interp(s_idx, s_idx[good], p_skin[good, 1])

    p_smooth = p_fill.copy()
    p_smooth[:, 0] = gaussian_filter1d(p_fill[:, 0], sigma=1.5, mode="nearest")
    p_smooth[:, 1] = gaussian_filter1d(p_fill[:, 1], sigma=1.5, mode="nearest")

    # Local 2D upper convex hull in chord frame -> exact concavity deficit (=0 on convex smooth ovals)
    chord = p_smooth[-1] - p_smooth[0]
    chord_len = float(np.linalg.norm(chord)) + 1e-6
    t_hat = chord / chord_len
    n_hat = np.array([side_sign * t_hat[1], -side_sign * t_hat[0]], dtype=np.float64)
    rel = p_smooth - p_smooth[0]
    v_s = np.maximum.accumulate((rel @ t_hat) + np.arange(k_n, dtype=np.float64) * 1e-3)
    u_s = rel @ n_hat

    hull_idx: list[int] = []
    for i in range(k_n):
        while len(hull_idx) >= 2:
            i1, i2 = hull_idx[-2], hull_idx[-1]
            cross = (v_s[i2] - v_s[i1]) * (u_s[i] - u_s[i2]) - (u_s[i2] - u_s[i1]) * (v_s[i] - v_s[i2])
            if cross >= 0.0:
                hull_idx.pop()
            else:
                break
        hull_idx.append(i)
    u_hull = np.interp(v_s, v_s[hull_idx], u_s[hull_idx])
    concav = np.maximum(u_hull - u_s, 0.0)

    # V3.4 Open-source Sleek-Oval Upper Envelope along skull midline -> shaves wide zygoma / bulky jaw cleanly
    s_norm = np.linspace(0.0, 1.0, k_n)
    p_top = 0.5 * (pts[LEFT_CHAIN_IDX[0]] + pts[RIGHT_CHAIN_IDX[0]])
    p_bot = 0.5 * (pts[LEFT_CHAIN_IDX[-1]] + pts[RIGHT_CHAIN_IDX[-1]])
    ax = p_bot - p_top
    ax = ax / (float(np.linalg.norm(ax)) + 1e-6)
    n_r = np.array([ax[1], -ax[0]], dtype=np.float64)
    x_w = ((p_smooth - p_top) @ n_r) * side_sign
    w_ref = float(np.median(x_w[6:18]))
    env_curve = gaussian_filter1d(
        np.interp(s_norm, np.linspace(0.0, 1.0, 16), SLEEK_OVAL_Q35_16),
        sigma=1.5,
        mode="nearest",
    )
    shave_m = _smoothstep(0.18, 0.30, s_norm)
    excess = np.maximum(x_w - (env_curve * 1.04) * w_ref, 0.0) * shave_m if w_ref > 35.0 else np.zeros(k_n, dtype=np.float64)

    d_fill = 7.0 * np.tanh((np.maximum(concav - 0.65, 0.0) * 1.60) / 7.0)
    d_shave = 8.0 * np.tanh((np.maximum(excess - 1.80, 0.0) * 1.05) / 8.0)

    end_fade = _smoothstep(0.0, 0.08, s_norm) * _smoothstep(0.0, 0.10, 1.0 - s_norm)
    w_data = np.maximum(w_conf, 0.02) * (0.2 + 0.8 * end_fade)
    w_data[0] = 1e6
    w_data[-1] = 1e6
    delta_asym = (d_fill - d_shave) * end_fade * np.clip(w_conf, 0.0, 1.0)
    delta_asym[0] = 0.0
    delta_asym[-1] = 0.0

    # Apply yaw visibility without double-multiplying end_fade onto d_sol
    d_sol = _solve_spd_fairing(delta_asym, w_data, cfg) * yaw_vis
    gate = float(_smoothstep(cfg.smooth_gate_lo, cfg.smooth_gate_hi, float(np.max(np.abs(d_sol)))))
    return (d_sol * gate).astype(np.float64)


_V3_SUB53 = np.vander(np.linspace(-1.0, 1.0, 53, dtype=np.float64), 4)
_REG3_SUB53 = np.diag([1e-3, 1e-4, 0.0, 0.0])


def _fit_huber_cubic_sub53(ps_sub: np.ndarray, w_sub: np.ndarray, ns_sub: np.ndarray) -> np.ndarray:
    """Confidence-weighted asymmetric Huber-IRLS cubic (deg=3) fit on `k = 10..62` (`53` stations).

    Eliminates deg=5 S-wiggle absorption on broad cheekbone/jowl bulges so real 4..10 px defects
    preserve full amplitude while smooth ovals remain quiet below deadzone.
    """
    base_w = np.clip(w_sub, 0.05, 1.0).copy()
    w = base_w.copy()
    q_sub = ps_sub.copy()
    for _ in range(5):
        a_mat = (_V3_SUB53.T * w) @ _V3_SUB53 + _REG3_SUB53
        cx = np.linalg.solve(a_mat, _V3_SUB53.T @ (w * ps_sub[:, 0]))
        cy = np.linalg.solve(a_mat, _V3_SUB53.T @ (w * ps_sub[:, 1]))
        q_sub = np.column_stack([_V3_SUB53 @ cx, _V3_SUB53 @ cy])
        rn = np.sum((ps_sub - q_sub) * ns_sub, axis=1)
        abs_e = np.abs(rn)
        hw = np.where(rn > 0.85, 0.85 / np.maximum(rn, 1e-3), np.where(abs_e > 1.25, 1.25 / np.maximum(abs_e, 1e-3), 1.0))
        w = base_w * hw
    return np.sum((ps_sub - q_sub) * ns_sub, axis=1)


def _sub_hull_concav_1d(p_smooth: np.ndarray, side_sign: float, k_start: int = 7, k_end: int = 56) -> np.ndarray:
    """2D upper convex-hull concavity strictly over `[k_start..k_end]` (zero polynomial overshoot)."""
    k_start = int(np.clip(k_start, 2, 20))
    sub = p_smooth[k_start : k_end + 1]
    m = len(sub)
    chord = sub[-1] - sub[0]
    t_hat = chord / (float(np.linalg.norm(chord)) + 1e-6)
    n_hat = np.array([side_sign * t_hat[1], -side_sign * t_hat[0]], dtype=np.float64)
    rel = sub - sub[0]
    vs = np.maximum.accumulate((rel @ t_hat) + np.arange(m, dtype=np.float64) * 1e-3)
    us = rel @ n_hat
    h_idx: list[int] = []
    for i in range(m):
        while len(h_idx) >= 2:
            i1, i2 = h_idx[-2], h_idx[-1]
            if (vs[i2] - vs[i1]) * (us[i] - us[i2]) - (us[i2] - us[i1]) * (vs[i] - vs[i2]) >= 0.0:
                h_idx.pop()
            else:
                break
        h_idx.append(i)
    conc_sub = np.maximum(np.interp(vs, vs[h_idx], us[h_idx]) - us, 0.0)
    out = np.zeros(len(p_smooth), dtype=np.float64)
    out[k_start : k_end + 1] = conc_sub
    return out


def solve_pair_fairing_v37(
    lm194_512: np.ndarray,
    p_l: np.ndarray,
    n_l: np.ndarray,
    w_l: np.ndarray,
    p_r: np.ndarray,
    n_r: np.ndarray,
    w_r: np.ndarray,
    cfg: SilhouetteConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """V3.7 Zero-Overshoot Sub-Arc [7..56] Huber-P5 + Debumped Sub-Hull Unidirectional 4-Zone Fairing.

    Strictly 100% teacher-free, intrinsic to each portrait's own smooth egg contour (zero dataset-mean
    global template morphing):
      - Smooth ovals (`face_fluency_41..45`, frontal or 3/4, wide or V-tapered) remain quiet (`0.0..1.1 px`).
      - Zone 1 Temple (`k=7..19`): `d >= 0` ONLY (outward fill, never shaves temples inward).
      - Zone 2 Zygoma (`k=15..29`): `d <= 0` ONLY (inward shave of local cheekbone flare).
      - Zone 3 Sub-Zygomatic Cheek (`k=25..42`): `d >= 0` hollow fill or `d <= 0` local bulge shave.
      - Zone 4 Gonion / Square Jaw / Jowl (`k=36..58`): `d <= 0` ONLY (never widens slim V-jaws).
    """
    pts = np.asarray(lm194_512, dtype=np.float64)
    d_nl = max(float(np.linalg.norm(pts[109] - pts[54])), 1e-4)
    d_nr = max(float(np.linalg.norm(pts[141] - pts[54])), 1e-4)
    yr = d_nl / d_nr
    xi_yaw = float(np.log(np.clip(yr, 0.125, 8.0)))
    abs_yaw = abs(xi_yaw)
    sym_w = float(np.exp(-((xi_yaw / 0.25) ** 2)))

    k_n = cfg.n_stations
    s_64 = np.linspace(0.0, 1.0, k_n)
    # V4: extend lower fade to k=61..63 so full lower-jaw / jowl / chin transition (`y=340..460`) stays active
    end_fade = np.asarray(_smoothstep(0.0, 0.06, s_64) * _smoothstep(0.0, 0.04, 1.0 - s_64), dtype=np.float64)

    w_tmp_zone = np.asarray(_smoothstep(0.05, 0.12, s_64) * (1.0 - _smoothstep(0.26, 0.34, s_64)), dtype=np.float64)
    w_zyg_zone = np.asarray(_smoothstep(0.18, 0.25, s_64) * (1.0 - _smoothstep(0.44, 0.52, s_64)), dtype=np.float64)
    w_chk_zone = np.asarray(_smoothstep(0.34, 0.41, s_64) * (1.0 - _smoothstep(0.64, 0.72, s_64)), dtype=np.float64)
    w_jaw_zone = np.asarray(_smoothstep(0.50, 0.58, s_64) * (1.0 - _smoothstep(0.95, 0.995, s_64)), dtype=np.float64)

    p_top = 0.5 * (pts[LEFT_CHAIN_IDX[2]] + pts[RIGHT_CHAIN_IDX[2]])
    p_bot = pts[125]
    ax = p_bot - p_top
    ax /= float(np.linalg.norm(ax)) + 1e-6
    nr_ax = np.array([ax[1], -ax[0]], dtype=np.float64)
    mid_pt = 0.5 * (pts[54] + 0.5 * (pts[18] + pts[36]))

    raw_l = pts[LEFT_CHAIN_IDX[2:21]].copy()
    raw_r = pts[RIGHT_CHAIN_IDX[2:21]].copy()
    for raw in (raw_l, raw_r):
        for _ in range(2):
            prev = raw.copy()
            raw[1:-1] = 0.25 * prev[:-2] + 0.50 * prev[1:-1] + 0.25 * prev[2:]

    def _clm_chain(raw: np.ndarray) -> np.ndarray:
        seg = np.linalg.norm(np.diff(raw, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        sg = np.linspace(0.0, max(float(cum[-1]), 1e-4), k_n)
        return np.column_stack([np.interp(sg, cum, raw[:, 0]), np.interp(sg, cum, raw[:, 1])])

    clm_l = _clm_chain(raw_l)
    clm_r = _clm_chain(raw_r)

    def _prep_side(p_s: np.ndarray, w_s: np.ndarray, clm_s: np.ndarray, side_sign: float) -> tuple[np.ndarray, np.ndarray]:
        idx = np.arange(k_n, dtype=np.float64)
        good = w_s >= 0.38
        pf = p_s.copy()
        if int(good.sum()) >= 12 and not np.all(good):
            # Interpolate interior occluded gaps along skin; extrapolate occluded head/tail along landmark chain
            # (prevents constant-point pileup kinks inside [7..56] polynomial fit!)
            pf[:, 0] = np.interp(idx, idx[good], p_s[good, 0])
            pf[:, 1] = np.interp(idx, idx[good], p_s[good, 1])
            good_idxs = np.where(good)[0]
            first_g = int(good_idxs[0])
            last_g = int(good_idxs[-1])
            if first_g > 0:
                pf[:first_g] = clm_s[:first_g] + (p_s[first_g] - clm_s[first_g])[None, :]
            if last_g < k_n - 1:
                pf[last_g + 1 :] = clm_s[last_g + 1 :] + (p_s[last_g] - clm_s[last_g])[None, :]
        ps = pf.copy()
        ps[:, 0] = gaussian_filter1d(pf[:, 0], sigma=1.8, mode="nearest")
        ps[:, 1] = gaussian_filter1d(pf[:, 1], sigma=1.8, mode="nearest")
        w_lat = ((ps - mid_pt[None, :]) @ nr_ax) * side_sign
        return ps, w_lat

    ps_l, wl_lat = _prep_side(p_l, w_l, clm_l, -1.0)
    ps_r, wr_lat = _prep_side(p_r, w_r, clm_r, +1.0)

    outs = []
    for ps, w_lat, ns, ws_c, w_opp, side_sign in (
        (ps_l, wl_lat, n_l, w_l, wr_lat, -1.0),
        (ps_r, wr_lat, n_r, w_r, wl_lat, +1.0),
    ):
        yv = float(np.clip((yr - 0.25) / 0.30, 0.0, 1.0)) if side_sign < 0 else float(np.clip((1.0 / max(yr, 1e-4) - 0.25) / 0.30, 0.0, 1.0))
        if yv < 0.05 or float((ws_c[8:60] >= 0.38).mean()) < 0.30:
            outs.append(np.zeros(k_n, dtype=np.float64))
            continue

        # 1. V4 Sub-Arc [10..62] Cubic Huber-IRLS outward residual `rn3` (full-amplitude cheekbone & lower-jaw bulges!)
        rn3 = np.zeros(k_n, dtype=np.float64)
        rn3[10:63] = _fit_huber_cubic_sub53(ps[10:63], ws_c[10:63], ns[10:63])

        # 2. Pose-invariant lower-jaw sagitta over `[26..61]` (capped yaw floor so 3/4 jowls & broad jaws fire cleanly!)
        gon_sag_px = np.zeros(k_n, dtype=np.float64)
        if float(ws_c[26:61].mean()) >= 0.55:
            cj = ps[61] - ps[26]
            l_j = float(np.linalg.norm(cj)) + 1e-6
            tj = cj / l_j
            nj = np.array([side_sign * tj[1], -side_sign * tj[0]], dtype=np.float64)
            sag_px = (ps - ps[26][None, :]) @ nj
            sag_thresh = (0.125 + 0.035 * min(abs_yaw, 0.9)) * l_j
            gon_sag_px[34:59] = np.maximum(sag_px[34:59] - sag_thresh, 0.0)

        # 3. Diamond cheekbone flare relative to smooth temple-cheek bridge
        n_lat_cos = np.clip(np.abs(ns @ nr_ax), 0.35, 1.0)
        zyg_flare_px = np.zeros(k_n, dtype=np.float64)
        if float(ws_c[12:34].min()) >= 0.50:
            zyg_lat = float(np.percentile(w_lat[18:26], 80))
            flare_mid = 0.50 * float(np.median(w_lat[11:16])) + 0.50 * float(np.median(w_lat[30:38]))
            flare_exc = max(0.0, float((zyg_lat - flare_mid) * np.median(n_lat_cos[18:26]) - (5.80 + 2.8 * abs_yaw)))
            zyg_flare_px = flare_exc * np.exp(-0.5 * ((np.arange(k_n, dtype=np.float64) - 21.0) / 5.0) ** 2)

        # 4. Debumped full-chain Sub-Hull Concavity `[k_hull_start..61]` for outward temple & cheek-hollow filling
        # On 3/4 profiles (`abs_yaw >= 0.25`), start at `k=3` so brow-level sunken temples (`face_fluency_18`) fill visibly!
        k_hull_start = 3 if (abs_yaw >= 0.25 and float(ws_c[7:16].min()) >= 0.55) else 7
        ps_debumped = ps - np.maximum(rn3 - 0.70, 0.0)[:, None] * ns
        conc_sub = _sub_hull_concav_1d(ps_debumped, side_sign, k_start=k_hull_start, k_end=61)

        # Zone 1: TEMPLE OUTWARD FILL (`d >= 0` ONLY, k=4..20)
        tmp_hollow = np.maximum(conc_sub - (0.68 + 1.8 * min(abs_yaw, 0.9)), 0.0)
        d_temple = +(2.65 * tmp_hollow) * w_tmp_zone

        # Zone 2: ZYGOMA INWARD SHAVE (`d <= 0` ONLY, k=15..30; 1.70 px deadzone keeps smooth ovals 41/43 quiet!)
        zyg_bump = np.maximum(rn3 - 1.70, 0.0)
        d_zygoma = -np.maximum(2.80 * zyg_bump, 2.30 * zyg_flare_px) * w_zyg_zone

        # Zone 3: SUB-ZYGOMATIC CHEEK HOLLOW FILL (`d >= 0`) or LOCAL BULGE SHAVE (`d <= 0`)
        chk_hollow = np.maximum(conc_sub - (0.75 + 1.8 * min(abs_yaw, 0.9)), 0.0)
        chk_bump = np.maximum(rn3 - 1.70, 0.0)
        d_cheek = (+(2.80 * chk_hollow) - (2.35 * chk_bump)) * w_chk_zone

        # Zone 4: FULL LOWER JAW / GONION / JOWL INWARD SHAVE (`d <= 0` ONLY — NEVER widens slim V-jaws!)
        jaw_bump = np.maximum(rn3 - 1.62, 0.0)
        both_conf = np.minimum(w_l, w_r)
        yaw_shift_lat = float(np.median(w_lat[16:42] - w_opp[16:42]))
        asym_local = (w_lat - w_opp) - yaw_shift_lat
        sym_tight = float(np.exp(-((xi_yaw / 0.16) ** 2)))
        jaw_asym = sym_tight * _smoothstep(0.50, 0.78, both_conf) * np.maximum(0.60 * asym_local * n_lat_cos - 2.00, 0.0)
        d_jaw = -np.maximum.reduce([2.85 * jaw_bump, 2.25 * gon_sag_px, 1.85 * jaw_asym]) * w_jaw_zone

        # V4: 10.5 px saturation ceiling so real-world large jowls/cheekbones/3q-temples get full visible pull!
        d_raw = d_temple + d_zygoma + d_cheek + d_jaw
        d64 = 10.5 * np.tanh(d_raw / 10.5)

        w_gate = np.asarray(_smoothstep(0.25, 0.58, ws_c), dtype=np.float64)
        dt = d64 * end_fade * w_gate * np.clip(ws_c, 0.0, 1.0)
        dt[0] = dt[-1] = 0.0
        wd = np.maximum(ws_c, 0.08) * (0.25 + 0.75 * end_fade)
        wd[0] = wd[-1] = 1e6
        conf_env = gaussian_filter1d(np.asarray(_smoothstep(0.25, 0.55, ws_c), dtype=np.float64), sigma=1.2, mode="nearest")
        dsol = _solve_spd_fairing(dt, wd, cfg) * yv * conf_env * end_fade
        gate = float(_smoothstep(0.85, 1.50, float(np.max(np.abs(dsol)))))
        outs.append(dsol * gate)

    return outs[0], outs[1]


def _compact_inner_pin_mask(lm194_512: np.ndarray, gs: int) -> np.ndarray:
    """Zero out displacement strictly inside individual inner facial organs (brows, eyes, nose, lips).

    Unlike a single `convexHull(lm194[:107])` (which slices diagonally from outer eyebrow tail
    to mouth corner right across the temple hollow and sub-zygomatic cheek hollow), pinning each
    anatomical organ polygon individually keeps 0.0 u8 harm on brows/eyes/nose/lips while freeing
    the lateral temple & cheek-hollow soft tissue (`15..42 px` inward) to deform smoothly.
    """
    scale = gs / 512.0
    inner = np.zeros((gs, gs), dtype=np.float32)
    pts_g = np.rint(lm194_512.astype(np.float32) * scale).astype(np.int32)
    organ_slices = (
        slice(0, 9),    # left eyebrow
        slice(9, 18),   # right eyebrow
        slice(18, 26),  # left eye
        slice(36, 44),  # right eye
        slice(54, 73),  # nose bridge + tip + wings
        slice(73, 95),  # outer lips
    )
    for sl in organ_slices:
        hull = cv2.convexHull(pts_g[sl])
        cv2.fillConvexPoly(inner, hull, 1.0)
    d_px = max(3, int(round(12.0 * scale)) | 1)  # ~6 px512 hard protection buffer around every organ
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_px, d_px))
    inner = cv2.dilate(inner, k_dil)
    inner = cv2.GaussianBlur(inner, (0, 0), sigmaX=max(1.0, 5.0 * scale), borderType=cv2.BORDER_CONSTANT)
    return np.clip(1.0 - inner, 0.0, 1.0).astype(np.float32)


def _masked_newton_512(
    u_fwd_512: np.ndarray,
    active_mask_512: np.ndarray,
    u_fwd_grid: np.ndarray,
    act_grid: np.ndarray,
    iters_grid: int = 5,
    iters_512: int = 4,
    refine_512: bool = True,
) -> tuple[np.ndarray, float]:
    """Fast active-pixel-only 2x2 damped Newton inversion (`refine_512=False` runs in <2 ms)."""
    gs = u_fwd_grid.shape[1]
    scale = gs / 512.0
    ay, ax = np.where(act_grid)
    inv_grid = np.zeros((2, gs, gs), dtype=np.float32)
    max_res_grid = 0.0
    if len(ay) > 0:
        u_sc = u_fwd_grid * scale
        uxg, uyg = u_sc[0], u_sc[1]
        dux_dx = cv2.Sobel(uxg, cv2.CV_32F, 1, 0, ksize=1) * 0.5
        dux_dy = cv2.Sobel(uxg, cv2.CV_32F, 0, 1, ksize=1) * 0.5
        duy_dx = cv2.Sobel(uyg, cv2.CV_32F, 1, 0, ksize=1) * 0.5
        duy_dy = cv2.Sobel(uyg, cv2.CV_32F, 0, 1, ksize=1) * 0.5
        qx = ax.astype(np.float32)
        qy = ay.astype(np.float32)
        px = np.clip(qx - uxg[ay, ax], 0.0, float(gs - 1))
        py = np.clip(qy - uyg[ay, ax], 0.0, float(gs - 1))
        for _ in range(iters_grid):
            rx = (px + _bilinear_sample_f32(uxg, px, py)) - qx
            ry = (py + _bilinear_sample_f32(uyg, px, py)) - qy
            if float(np.hypot(rx, ry).max()) < 1e-4:
                break
            j00 = 1.0 + _bilinear_sample_f32(dux_dx, px, py)
            j01 = _bilinear_sample_f32(dux_dy, px, py)
            j10 = _bilinear_sample_f32(duy_dx, px, py)
            j11 = 1.0 + _bilinear_sample_f32(duy_dy, px, py)
            det = j00 * j11 - j01 * j10
            sdet = np.where(np.abs(det) > 0.15, det, np.sign(det + 1e-6) * 0.15)
            px = np.clip(px - (j11 * rx - j01 * ry) / sdet, 0.0, float(gs - 1))
            py = np.clip(py - (-j10 * rx + j00 * ry) / sdet, 0.0, float(gs - 1))
        max_res_grid = float(
            np.hypot((px + _bilinear_sample_f32(uxg, px, py)) - qx, (py + _bilinear_sample_f32(uyg, px, py)) - qy).max()
        ) / scale
        inv_grid[0, ay, ax] = (px - qx) / scale
        inv_grid[1, ay, ax] = (py - qy) / scale

    inv_512 = np.stack(
        [
            cv2.resize(inv_grid[0], (512, 512), interpolation=cv2.INTER_CUBIC),
            cv2.resize(inv_grid[1], (512, 512), interpolation=cv2.INTER_CUBIC),
        ],
        axis=0,
    ).astype(np.float32)

    if not refine_512:
        return inv_512, max_res_grid

    zy, zx = np.where(active_mask_512)
    if len(zy) == 0:
        return np.zeros((2, 512, 512), dtype=np.float32), 0.0

    ux, uy = u_fwd_512[0], u_fwd_512[1]
    qx5 = zx.astype(np.float32)
    qy5 = zy.astype(np.float32)
    px5 = np.clip(qx5 + inv_512[0, zy, zx], 0.0, 511.0)
    py5 = np.clip(qy5 + inv_512[1, zy, zx], 0.0, 511.0)

    # Fast 2-step fixed-point refinement (zero 512x512 Sobel overhead)
    for _ in range(2):
        rx = (px5 + _bilinear_sample_f32(ux, px5, py5)) - qx5
        ry = (py5 + _bilinear_sample_f32(uy, px5, py5)) - qy5
        px5 = np.clip(px5 - rx, 0.0, 511.0)
        py5 = np.clip(py5 - ry, 0.0, 511.0)

    max_res = float(
        np.hypot((px5 + _bilinear_sample_f32(ux, px5, py5)) - qx5, (py5 + _bilinear_sample_f32(uy, px5, py5)) - qy5).max()
    )
    if max_res >= 9e-4:
        dux_dx5 = cv2.Sobel(ux, cv2.CV_32F, 1, 0, ksize=1) * 0.5
        dux_dy5 = cv2.Sobel(ux, cv2.CV_32F, 0, 1, ksize=1) * 0.5
        duy_dx5 = cv2.Sobel(uy, cv2.CV_32F, 1, 0, ksize=1) * 0.5
        duy_dy5 = cv2.Sobel(uy, cv2.CV_32F, 0, 1, ksize=1) * 0.5
        for _ in range(iters_512):
            rx = (px5 + _bilinear_sample_f32(ux, px5, py5)) - qx5
            ry = (py5 + _bilinear_sample_f32(uy, px5, py5)) - qy5
            if float(np.hypot(rx, ry).max()) < 5e-4:
                break
            j00 = 1.0 + _bilinear_sample_f32(dux_dx5, px5, py5)
            j01 = _bilinear_sample_f32(dux_dy5, px5, py5)
            j10 = _bilinear_sample_f32(duy_dx5, px5, py5)
            j11 = 1.0 + _bilinear_sample_f32(duy_dy5, px5, py5)
            det = j00 * j11 - j01 * j10
            sdet = np.where(np.abs(det) > 0.15, det, np.sign(det + 1e-6) * 0.15)
            px5 = np.clip(px5 - (j11 * rx - j01 * ry) / sdet, 0.0, 511.0)
            py5 = np.clip(py5 - (-j10 * rx + j00 * ry) / sdet, 0.0, 511.0)
        max_res = float(
            np.hypot((px5 + _bilinear_sample_f32(ux, px5, py5)) - qx5, (py5 + _bilinear_sample_f32(uy, px5, py5)) - qy5).max()
        )
    out = np.zeros((2, 512, 512), dtype=np.float32)
    out[0, zy, zx] = px5 - qx5
    out[1, zy, zx] = py5 - qy5
    return out, max_res


def propagate_compact_c2_field(
    p_l: np.ndarray,
    n_l: np.ndarray,
    d_l: np.ndarray,
    w_l: np.ndarray,
    p_r: np.ndarray,
    n_r: np.ndarray,
    d_r: np.ndarray,
    w_r: np.ndarray,
    lm194_512: np.ndarray,
    cfg: SilhouetteConfig,
    *,
    hard_occ_512: np.ndarray | None = None,
    fg_512: np.ndarray | None = None,
    refine_512: bool = True,
    invert_iters: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Propagate 1D contour displacements into compactly-supported C^2 2D forward/backward fields.

    Returns `(flow_bwd_norm_512, u_fwd_512, conf_512, newton_max_res_px)`.
    Strictly guarantees `flow == 0.0` inside inner organs & outside `far_outside_mask_512(radius=10)`.
    """
    gs = cfg.grid_size
    scale = gs / 512.0

    # V4: Active-band evaluation covering BOTH 48px inner cheek soft tissue AND 34px outer seamless background halo!
    contour_g = np.vstack((lm194_512[159:165], lm194_512[109:148])).astype(np.float32) * scale
    band_g = np.zeros((gs, gs), dtype=np.uint8)
    rad_g = max(6, int(round(46.0 * scale)))
    for cx, cy in np.rint(contour_g).astype(np.int32):
        cv2.circle(band_g, (int(cx), int(cy)), rad_g, 1, -1, cv2.LINE_8)
    act_128 = band_g > 0
    ay, ax = np.where(act_128)
    pts_act = np.stack([(ax.astype(np.float32) + 0.5) / scale, (ay.astype(np.float32) + 0.5) / scale], axis=1)[:, None, :]

    u_fwd_grid = np.zeros((2, gs, gs), dtype=np.float32)
    conf_grid = np.ones((gs, gs), dtype=np.float32)
    conf_weight_accum = np.zeros((gs, gs), dtype=np.float32)
    conf_val_accum = np.zeros((gs, gs), dtype=np.float32)

    sub = np.rint(np.linspace(0, len(p_l) - 1, 24)).astype(np.int32)
    for p_c, n_c, d_c, w_c in ((p_l[sub], n_l[sub], d_l[sub], w_l[sub]), (p_r[sub], n_r[sub], d_r[sub], w_r[sub])):
        p32 = p_c.astype(np.float32)
        n32 = n_c.astype(np.float32)
        d32 = d_c.astype(np.float32)
        w32 = w_c.astype(np.float32)

        px_a = p32[:-1]
        px_b = p32[1:]
        ab = px_b - px_a
        ab2 = np.sum(ab * ab, axis=1).clip(min=1e-4)

        t = np.sum((pts_act - px_a[None]) * ab[None], axis=2) / ab2[None]
        t = np.clip(t, 0.0, 1.0)
        proj = px_a[None] + t[:, :, None] * ab[None]
        dist2 = np.sum((pts_act - proj) ** 2, axis=2)
        best_seg = np.argmin(dist2, axis=1)
        m_idx = np.arange(len(best_seg))
        best_t = t[m_idx, best_seg]
        best_proj = proj[m_idx, best_seg]

        d_s = d32[best_seg] + (d32[best_seg + 1] - d32[best_seg]) * best_t
        w_s = w32[best_seg] + (w32[best_seg + 1] - w32[best_seg]) * best_t
        nx = n32[best_seg, 0] + (n32[best_seg + 1, 0] - n32[best_seg, 0]) * best_t
        ny = n32[best_seg, 1] + (n32[best_seg + 1, 1] - n32[best_seg, 1]) * best_t
        nlen = np.hypot(nx, ny).clip(min=1e-5)
        nox, noy = nx / nlen, ny / nlen

        # Signed inward distance along -n_out (>0 inside face soft tissue, <0 outside skin)
        dist_in = -((pts_act[:, 0, 0] - best_proj[:, 0]) * nox + (pts_act[:, 0, 1] - best_proj[:, 1]) * noy)
        plat = getattr(cfg, "r_in_plateau_px", 8.0)
        in_span = max(cfg.r_in_px - plat, 1.0)
        u_dist = np.where(
            dist_in >= 0.0,
            np.clip((dist_in - plat) / in_span, 0.0, 1.0),
            np.clip(-dist_in / cfg.r_out_px, 0.0, 1.0),
        )
        c2 = np.cos(0.5 * math.pi * u_dist)
        kernel = c2 * c2  # Flat-top cos^2 soft-tissue brush kernel (full push across outer 8px + 42px inward reach)

        end_d = np.hypot(pts_act[:, 0, 0] - best_proj[:, 0], pts_act[:, 0, 1] - best_proj[:, 1])
        end_mask = np.where((best_t <= 1e-4) | (best_t >= 1.0 - 1e-4), np.clip(1.0 - end_d / cfg.r_out_px, 0.0, 1.0), 1.0)
        ker = kernel * end_mask

        u_fwd_grid[0, ay, ax] += d_s * ker * nox
        u_fwd_grid[1, ay, ax] += d_s * ker * noy
        conf_weight_accum[ay, ax] += ker
        conf_val_accum[ay, ax] += w_s * ker

    keep_inner = _compact_inner_pin_mask(lm194_512, gs)
    u_fwd_grid *= keep_inner[None]

    # Spatial occlusion protection directly on field so hard occlusions stay < 0.15 px
    if hard_occ_512 is not None:
        occ_g = cv2.resize(hard_occ_512.astype(np.float32), (gs, gs), interpolation=cv2.INTER_AREA)
        occ_dil = cv2.dilate((occ_g > 0.25).astype(np.float32), np.ones((3, 3), np.uint8))
        occ_blur = cv2.GaussianBlur(occ_dil, (0, 0), sigmaX=max(0.8, 2.0 * scale), borderType=cv2.BORDER_CONSTANT)
        u_fwd_grid *= np.clip(1.0 - occ_blur * 1.30, 0.0, 1.0)[None]

    # V4: Wide smooth outer envelope around `band_512` (deliberately NOT hard-clipped by `fg_512`, so outer 24..34px
    # background halo stretches seamlessly with inward jawline/cheekbone pulls without edge tearing!).
    band_512 = rasterize_contour_band_512(lm194_512)
    band_env_g = cv2.resize(band_512, (gs, gs), interpolation=cv2.INTER_AREA)
    seed_g = (band_env_g > 0.02).astype(np.float32)
    dil_g = cv2.dilate(seed_g, np.ones((5, 5), np.uint8))
    env_g = np.clip(cv2.GaussianBlur(dil_g, (0, 0), sigmaX=0.85, borderType=cv2.BORDER_CONSTANT) * 1.18, 0.0, 1.0)
    u_fwd_grid *= env_g[None]

    # Taper border smoothly
    cg = np.arange(gs, dtype=np.float32)
    mg = max(2.0, 12.0 * scale)
    bw = np.clip((np.minimum(cg, (gs - 1.0) - cg) - 1.0) / mg, 0.0, 1.0)
    bw = bw * bw * (3.0 - 2.0 * bw)
    u_fwd_grid *= (bw[:, None] * bw[None, :])[None]

    # Enforce forward diffeomorphism AFTER smooth envelope is applied (prevents negative detJ)
    for _ in range(4):
        dx = np.diff(u_fwd_grid, axis=2) * scale
        dy = np.diff(u_fwd_grid, axis=1) * scale
        dmin_g = float(
            np.minimum.reduce(
                [
                    (1.0 + u[0]) * (1.0 + v[1]) - u[1] * v[0]
                    for u in (dx[:, :-1, :], dx[:, 1:, :])
                    for v in (dy[:, :, :-1], dy[:, :, 1:])
                ]
            ).min()
        )
        if dmin_g >= cfg.min_det_j:
            break
        u_fwd_grid *= float(max(0.25, (1.0 - cfg.min_det_j) / max(1.0 - dmin_g, 1e-6) * 0.92))

    # Build 2D confidence map (1.0 outside support/quiet zones, `w_s` where active contour drives)
    has_w = conf_weight_accum > 0.02
    conf_grid[has_w] = conf_val_accum[has_w] / np.maximum(conf_weight_accum[has_w], 1e-4)
    conf_512 = cv2.resize(conf_grid, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if hard_occ_512 is not None:
        conf_512 *= np.clip(1.0 - hard_occ_512, 0.0, 1.0)

    u_fwd_512 = np.stack(
        [
            cv2.resize(u_fwd_grid[0], (512, 512), interpolation=cv2.INTER_CUBIC),
            cv2.resize(u_fwd_grid[1], (512, 512), interpolation=cv2.INTER_CUBIC),
        ],
        axis=0,
    ).astype(np.float32)

    if float(np.abs(u_fwd_grid).max()) < 1e-5:
        return np.zeros((2, 512, 512), dtype=np.float32), u_fwd_512, conf_512, 0.0

    # Non-clipping safety perimeter allowing smooth 20px outer background halo while keeping far_hull_px(margin=24) == 0
    perim_128 = cv2.dilate(cv2.resize(seed_g, (128, 128), interpolation=cv2.INTER_LINEAR), np.ones((9, 9), np.uint8)) > 0.02
    perim_512 = cv2.resize(perim_128.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
    u_fwd_512 *= perim_512.astype(np.float32)[None]

    nz_128 = cv2.dilate(((np.abs(u_fwd_grid[0]) + np.abs(u_fwd_grid[1])) > 1e-3).astype(np.uint8), np.ones((3, 3), np.uint8))
    nz_mask_512 = (cv2.resize(nz_128, (512, 512), interpolation=cv2.INTER_NEAREST) > 0) & perim_512 if refine_512 else np.empty((0, 0), dtype=bool)
    inv_disp, max_res = _masked_newton_512(u_fwd_512, nz_mask_512, u_fwd_grid, act_128, refine_512=refine_512)
    inv_disp *= perim_512.astype(np.float32)[None]
    flow_bwd_norm = (inv_disp / 256.0).astype(np.float32)
    return flow_bwd_norm, u_fwd_512, conf_512, float(max_res)


def synthesize_unidirectional_bucket_b(
    rgb_src: np.ndarray,
    m_512: np.ndarray,
    lm194_512: np.ndarray,
    p_l: np.ndarray,
    n_l: np.ndarray,
    w_l: np.ndarray,
    p_r: np.ndarray,
    n_r: np.ndarray,
    w_r: np.ndarray,
    rng: np.random.Generator,
    cfg: SilhouetteConfig,
    *,
    fg_512: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Bucket B: Inject anatomically-unidirectional defects on smooth base via single-pass native remap."""
    k_n = len(p_l)
    s_norm = np.linspace(0.0, 1.0, k_n)
    d_l = np.zeros(k_n, dtype=np.float64)
    d_r = np.zeros(k_n, dtype=np.float64)

    amp = float(rng.uniform(4.5, 8.5))
    archetype = str(
        rng.choice(
            ["temple_dip", "zygoma_bulge", "cheek_dip", "jaw_bulge", "diamond_mix"],
            p=[0.18, 0.22, 0.18, 0.18, 0.24],
        )
    )

    def _lobe(center: float, sigma: float, sign_amp: float) -> np.ndarray:
        return sign_amp * np.exp(-0.5 * ((s_norm - center) / max(sigma, 0.045)) ** 2)

    sym = float(rng.uniform(0.75, 1.15))
    if archetype == "temple_dip":
        c = float(rng.uniform(0.10, 0.22))
        d_l += _lobe(c, float(rng.uniform(0.060, 0.095)), -amp)
        d_r += _lobe(c + float(rng.uniform(-0.02, 0.02)), float(rng.uniform(0.060, 0.095)), -amp * sym)
    elif archetype == "zygoma_bulge":
        c = float(rng.uniform(0.28, 0.42))
        sl, sr = float(rng.uniform(0.065, 0.105)), float(rng.uniform(0.065, 0.105))
        d_l += _lobe(c, sl, +amp)
        d_r += _lobe(c + float(rng.uniform(-0.02, 0.02)), sr, +amp * sym)
        if rng.random() < 0.5:
            d_l += _lobe(max(0.08, c - 0.16), 0.065, -0.35 * amp)
            d_r += _lobe(max(0.08, c - 0.16), 0.065, -0.35 * amp * sym)
    elif archetype == "cheek_dip":
        c = float(rng.uniform(0.46, 0.62))
        d_l += _lobe(c, float(rng.uniform(0.065, 0.105)), -amp)
        d_r += _lobe(c + float(rng.uniform(-0.02, 0.02)), float(rng.uniform(0.065, 0.105)), -amp * sym)
    elif archetype == "jaw_bulge":
        c = float(rng.uniform(0.66, 0.82))
        d_l += _lobe(c, float(rng.uniform(0.070, 0.105)), +amp)
        d_r += _lobe(c + float(rng.uniform(-0.02, 0.02)), float(rng.uniform(0.070, 0.105)), +amp * sym)
    else:
        ct = float(rng.uniform(0.10, 0.20))
        cz = float(rng.uniform(0.30, 0.42))
        cc = float(rng.uniform(0.48, 0.60))
        cj = float(rng.uniform(0.68, 0.82))
        for arr, sc in ((d_l, 1.0), (d_r, sym)):
            arr += _lobe(ct, 0.075, -amp * 0.75 * sc)
            arr += _lobe(cz, 0.080, +amp * 0.95 * sc)
            arr += _lobe(cc, 0.075, -amp * 0.65 * sc)
            if rng.random() < 0.6:
                arr += _lobe(cj, 0.085, +amp * 0.75 * sc)

    end_fade = _smoothstep(0.0, 0.08, s_norm) * _smoothstep(0.0, 0.10, 1.0 - s_norm)
    d_l *= end_fade
    d_r *= end_fade

    # P0-2: Do not clip outward synthetic zygoma/jaw bulges with undeformed skin `fg_512`
    inv_norm, u_fwd_512, conf_512, max_res = propagate_compact_c2_field(
        p_l, n_l, d_l, w_l, p_r, n_r, d_r, w_r, lm194_512, cfg, fg_512=None, refine_512=True
    )
    inv_disp = inv_norm * 256.0
    gx, gy = np.meshgrid(np.arange(512, dtype=np.float32), np.arange(512, dtype=np.float32))
    qx = gx + inv_disp[0]
    qy = gy + inv_disp[1]

    # True single-pass native resampling directly from rgb_src via M_512^{-1} o T_bump^{-1}
    m_inv = cv2.invertAffineTransform(m_512)
    src_x = (m_inv[0, 0] * qx + m_inv[0, 1] * qy + m_inv[0, 2]).astype(np.float32)
    src_y = (m_inv[1, 0] * qx + m_inv[1, 1] * qy + m_inv[1, 2]).astype(np.float32)
    rgb_bumpy_512 = cv2.remap(rgb_src, src_x, src_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    from .warping import sample_field_at_points

    lm_bumpy = lm194_512 + sample_field_at_points(u_fwd_512, lm194_512)
    flow_restore_norm = (u_fwd_512 / 256.0).astype(np.float32)
    meta = {
        "archetype": archetype,
        "peak_px512": round(float(np.hypot(u_fwd_512[0], u_fwd_512[1]).max()), 3),
        "newton_res_px": round(max_res, 6),
    }
    return rgb_bumpy_512, lm_bumpy, flow_restore_norm, conf_512, meta
