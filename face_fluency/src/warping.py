"""Teacher-free MirrorPPR Similarity MLS LLW, exact inverse synthesis, and Route-2 C² geometric smoother."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .config import WarpConfig
from .geometry import (
    CONTOUR_ZONES,
    INNER_ANCHOR_IDX,
    LEFT_CHAIN_IDX,
    RIGHT_CHAIN_IDX,
    jacobian_min_and_folds,
)


def _chain_outward_normals(pts_chain: np.ndarray, outward_sign: float) -> np.ndarray:
    """Compute unit outward normals along a top-down contour chain (`outward_sign=-1` left, `+1` right)."""
    n = len(pts_chain)
    tang = np.zeros_like(pts_chain, dtype=np.float64)
    tang[1:-1] = pts_chain[2:] - pts_chain[:-2]
    tang[0] = pts_chain[1] - pts_chain[0]
    tang[-1] = pts_chain[-1] - pts_chain[-2]
    tlen = np.linalg.norm(tang, axis=1, keepdims=True).clip(min=1e-6)
    tu = tang / tlen
    return np.stack([outward_sign * tu[:, 1], -outward_sign * tu[:, 0]], axis=1)


def similarity_mls_grid(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    grid_size: int = 128,
    canvas_size: float = 512.0,
    alpha: float = 1.0,
    eps: float = 1e-3,
) -> np.ndarray:
    """Exact MirrorPPR Appendix A.2 Similarity Moving Least Squares (Eq. A.1-A.3) via algebraic GEMM.

    Maps canonical grid points `p` in `[0, canvas_size)` to `T(p)` driven by `src_pts -> dst_pts`.
    Returns displacement `u = T(p) - p` of shape `(2, grid_size, grid_size)` in `canvas_size` pixels.
    """
    half = 0.5 * float(canvas_size)
    p = (np.asarray(src_pts, dtype=np.float64) - half).astype(np.float32)
    q = (np.asarray(dst_pts, dtype=np.float64) - half).astype(np.float32)

    coords = (np.linspace(0.5 * canvas_size / grid_size, canvas_size - 0.5 * canvas_size / grid_size, grid_size) - half).astype(np.float32)
    gx, gy = np.meshgrid(coords, coords)
    vx = gx.ravel()
    vy = gy.ravel()

    dx_vn = vx[:, None] - p[None, :, 0]
    dy_vn = vy[:, None] - p[None, :, 1]
    dist2 = dx_vn * dx_vn + dy_vn * dy_vn
    if abs(alpha - 1.0) > 1e-6:
        w = 1.0 / (np.power(dist2, np.float32(alpha)) + np.float32(eps))
    else:
        w = 1.0 / (dist2 + np.float32(eps))

    px, py = p[:, 0], p[:, 1]
    qx, qy = q[:, 0], q[:, 1]
    feats = np.column_stack([
        px,
        py,
        qx,
        qy,
        px * qx + py * qy,
        px * qy - py * qx,
        px * px + py * py,
    ]).astype(np.float32)

    w_sum = np.maximum(w.sum(axis=1), np.float32(1e-12))
    sums = w @ feats  # (M, 7) single BLAS GEMM

    ps_x = sums[:, 0] / w_sum
    ps_y = sums[:, 1] / w_sum
    qs_x = sums[:, 2] / w_sum
    qs_y = sums[:, 3] / w_sum

    s1 = sums[:, 4] - w_sum * (ps_x * qs_x + ps_y * qs_y)
    s2 = sums[:, 5] - w_sum * (ps_x * qs_y - ps_y * qs_x)
    mu_s = np.maximum(sums[:, 6] - w_sum * (ps_x * ps_x + ps_y * ps_y), np.float32(1e-6))

    dx = vx - ps_x
    dy = vy - ps_y
    fx = qs_x + (s1 * dx - s2 * dy) / mu_s
    fy = qs_y + (s2 * dx + s1 * dy) / mu_s

    disp_x = (fx - vx).reshape(grid_size, grid_size)
    disp_y = (fy - vy).reshape(grid_size, grid_size)
    return np.stack([disp_x, disp_y], axis=0).astype(np.float32)


def _contour_support_envelope_grid(lm194_512: np.ndarray, grid_size: int = 128) -> np.ndarray:
    """Smooth spatial envelope [0, 1] confined to outer facial contour (zeros inner organs & far bg)."""
    scale = grid_size / 512.0
    contour = np.vstack((lm194_512[159:165], lm194_512[109:148])).astype(np.float32) * scale
    band = np.zeros((grid_size, grid_size), dtype=np.float32)
    r = max(4, int(round(30 * scale)))
    t = max(4, int(round(30 * scale)))
    for cx, cy in np.rint(contour).astype(np.int32):
        cv2.circle(band, (int(cx), int(cy)), r, 1.0, t, cv2.LINE_8)

    # Pin inner facial organs (eyes, brows, nose, mouth) to zero displacement
    inner = np.zeros((grid_size, grid_size), dtype=np.float32)
    # Convex hull of inner anchors [0..107] (eyes, brows, nose, mouth)
    inner_pts = np.rint(lm194_512[:107].astype(np.float32) * scale).astype(np.int32)
    hull = cv2.convexHull(inner_pts)
    cv2.fillConvexPoly(inner, hull, 1.0)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner = cv2.erode(inner, k_erode)

    env = np.clip(band * (1.0 - inner), 0.0, 1.0)
    # Taper to 0 near canvas borders (4 px margin on grid)
    m = max(2, int(round(12 * scale)))
    win_y = np.ones(grid_size, dtype=np.float32)
    win_x = np.ones(grid_size, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, m, dtype=np.float32)))
    win_y[:m] = ramp
    win_y[-m:] = ramp[::-1]
    win_x[:m] = ramp
    win_x[-m:] = ramp[::-1]
    env *= win_y[:, None] * win_x[None, :]

    sigma = max(1.0, 6.0 * scale)
    env = cv2.GaussianBlur(env, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_CONSTANT)
    return np.clip(env * 1.15, 0.0, 1.0).astype(np.float32)


def sample_llw_contour_perturbation(
    lm194_512: np.ndarray,
    rng: np.random.Generator,
    cfg: WarpConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Sample a MirrorPPR-style LLW contour perturbation `u_512` (2, 512, 512) in px512 units.

    Perturbs selected anatomical zones (temple, zygoma, cheek, jaw) along outward normals
    using Similarity MLS + smooth contour-band envelope, ensuring strict diffeomorphism
    (`min_det_J >= cfg.min_forward_det_j`) and exact zero movement on inner organs.
    """
    lm = np.asarray(lm194_512, dtype=np.float64)
    left_pts = lm[LEFT_CHAIN_IDX]
    right_pts = lm[RIGHT_CHAIN_IDX]
    left_n = _chain_outward_normals(left_pts, -1.0)
    right_n = _chain_outward_normals(right_pts, +1.0)

    # Quantile-controlled peak amplitude in px512
    bucket = int(rng.choice(3, p=cfg.bucket_probs))
    lo, hi = (cfg.subtle_range_px, cfg.typical_range_px, cfg.strong_range_px)[bucket]
    base_amp = float(rng.uniform(lo, hi))

    # Choose realistic anatomical archetype or random zone mix
    archetype = str(rng.choice(
        ["diamond", "square_jaw", "temple_dip", "cheek_hollow", "zygoma_wide", "multi_wavy", "asymmetric"],
        p=[0.20, 0.20, 0.14, 0.14, 0.12, 0.12, 0.08],
    ))

    disp_l = np.zeros(len(LEFT_CHAIN_IDX), dtype=np.float64)
    disp_r = np.zeros(len(RIGHT_CHAIN_IDX), dtype=np.float64)
    s_idx = np.arange(len(LEFT_CHAIN_IDX), dtype=np.float64)

    def _add_lobe(arr: np.ndarray, center: float, sigma: float, amp: float) -> None:
        arr += amp * np.exp(-0.5 * ((s_idx - center) / max(sigma, 0.8)) ** 2)

    def _zone_center(zone: str) -> float:
        a, b = CONTOUR_ZONES[zone]
        return float(rng.uniform(a, b))

    if archetype == "diamond":
        # Sunken temples (-), prominent cheekbones (+), hollow mid-cheeks (-)
        c_t, c_z, c_c = _zone_center("temple"), _zone_center("zygoma"), _zone_center("cheek")
        sym = float(rng.uniform(0.75, 1.15))
        for arr, sc in ((disp_l, 1.0), (disp_r, sym)):
            _add_lobe(arr, c_t + rng.uniform(-0.4, 0.4), rng.uniform(0.95, 1.45), -base_amp * 0.80 * sc)
            _add_lobe(arr, c_z + rng.uniform(-0.4, 0.4), rng.uniform(0.85, 1.35), +base_amp * 0.95 * sc)
            _add_lobe(arr, c_c + rng.uniform(-0.4, 0.4), rng.uniform(0.95, 1.45), -base_amp * 0.75 * sc)
    elif archetype == "square_jaw":
        # Bulging mandible/jowl (+) with optional slight cheek dip (-)
        c_j = _zone_center("jaw")
        sym = float(rng.uniform(0.75, 1.15))
        for arr, sc in ((disp_l, 1.0), (disp_r, sym)):
            _add_lobe(arr, c_j + rng.uniform(-0.4, 0.4), rng.uniform(1.05, 1.55), +base_amp * sc)
            if rng.random() < 0.5:
                _add_lobe(arr, _zone_center("cheek"), rng.uniform(0.90, 1.40), -base_amp * 0.55 * sc)
    elif archetype == "temple_dip":
        c_t = _zone_center("temple")
        sym = float(rng.uniform(0.6, 1.15)) if rng.random() < 0.8 else 0.0
        _add_lobe(disp_l, c_t, rng.uniform(0.95, 1.50), -base_amp)
        _add_lobe(disp_r, c_t + rng.uniform(-0.4, 0.4), rng.uniform(0.95, 1.50), -base_amp * sym)
    elif archetype == "cheek_hollow":
        c_c = _zone_center("cheek")
        sym = float(rng.uniform(0.6, 1.15)) if rng.random() < 0.8 else 0.0
        _add_lobe(disp_l, c_c, rng.uniform(0.95, 1.55), -base_amp)
        _add_lobe(disp_r, c_c + rng.uniform(-0.4, 0.4), rng.uniform(0.95, 1.55), -base_amp * sym)
    elif archetype == "zygoma_wide":
        c_z = _zone_center("zygoma")
        sym = float(rng.uniform(0.7, 1.15))
        _add_lobe(disp_l, c_z, rng.uniform(0.85, 1.40), +base_amp)
        _add_lobe(disp_r, c_z + rng.uniform(-0.4, 0.4), rng.uniform(0.85, 1.40), +base_amp * sym)
    elif archetype == "multi_wavy":
        # Random alternating凹凸 oscillations along contour to teach local curvature flattening
        for arr in (disp_l, disp_r):
            n_lobes = int(rng.integers(2, 5))
            for _ in range(n_lobes):
                c = float(rng.uniform(2.5, 19.5))
                s = float(rng.uniform(0.85, 1.45))
                sgn = 1.0 if rng.random() < 0.5 else -1.0
                _add_lobe(arr, c, s, sgn * base_amp * float(rng.uniform(0.60, 1.05)))
    else:
        # Single-side or strongly asymmetric bulge/dip
        side_arr = disp_l if rng.random() < 0.5 else disp_r
        zone = str(rng.choice(["temple", "zygoma", "cheek", "jaw"]))
        sgn = -1.0 if zone in ("temple", "cheek") else (+1.0 if rng.random() < 0.75 else -1.0)
        _add_lobe(side_arr, _zone_center(zone), rng.uniform(0.95, 1.55), sgn * base_amp)

    # Optional zero-mean sign balancing so E[flow(x, y)] == 0 across all contour zones
    if cfg.balanced_signs and rng.random() < 0.5:
        disp_l = -disp_l
        disp_r = -disp_r

    # Pin endpoints smoothly (index 0, 1 top forehead and index 21, 22 near chin tip)
    pin = np.ones_like(s_idx)
    pin[:2] = [0.0, 0.35]
    pin[-2:] = [0.35, 0.0]
    disp_l *= pin
    disp_r *= pin

    # Build MirrorPPR MLS control point pairs (src = clean, dst = perturbed)
    # Use every point on the two chains (excluding duplicated chin tip 125) + inner anchors + border anchors
    l_src = left_pts[:-1]
    l_dst = l_src + disp_l[:-1, None] * left_n[:-1]
    r_src = right_pts[:-1]
    r_dst = r_src + disp_r[:-1, None] * right_n[:-1]
    chin_src = lm[125:126]
    chin_dst = chin_src.copy()

    # Subsample inner facial anchors for fast MLS without sacrificing lock
    inner_sub = INNER_ANCHOR_IDX[::3]
    inner_pts = lm[inner_sub]
    border = np.array(
        [
            [0.0, 0.0], [170.0, 0.0], [340.0, 0.0], [511.0, 0.0],
            [0.0, 170.0], [511.0, 170.0], [0.0, 340.0], [511.0, 340.0],
            [0.0, 511.0], [170.0, 511.0], [340.0, 511.0], [511.0, 511.0],
        ],
        dtype=np.float64,
    )

    src_all = np.vstack([l_src, r_src, chin_src, inner_pts, border])
    dst_all = np.vstack([l_dst, r_dst, chin_dst, inner_pts, border])

    u_grid = similarity_mls_grid(src_all, dst_all, grid_size=cfg.grid_size, canvas_size=512.0, alpha=1.0, eps=2.0)
    env_grid = _contour_support_envelope_grid(lm, grid_size=cfg.grid_size)
    u_grid *= env_grid[None]

    # Enforce strict diffeomorphism on coarse grid, then verify & enforce on final 512x512 cubic field
    for _ in range(4):
        dx = np.diff(u_grid, axis=2) * (cfg.grid_size / 512.0)
        dy = np.diff(u_grid, axis=1) * (cfg.grid_size / 512.0)
        det_grid = np.minimum.reduce(
            [
                (1.0 + u[0]) * (1.0 + v[1]) - u[1] * v[0]
                for u in (dx[:, :-1, :], dx[:, 1:, :])
                for v in (dy[:, :, :-1], dy[:, :, 1:])
            ]
        )
        dmin = float(det_grid.min())
        if dmin >= cfg.min_forward_det_j:
            break
        scale = max(0.3, (1.0 - cfg.min_forward_det_j) / max(1.0 - dmin, 1e-6) * 0.92)
        u_grid *= float(scale)

    u_512 = np.stack(
        [
            cv2.resize(u_grid[0], (512, 512), interpolation=cv2.INTER_CUBIC),
            cv2.resize(u_grid[1], (512, 512), interpolation=cv2.INTER_CUBIC),
        ],
        axis=0,
    ).astype(np.float32)

    # Zero out outer 8px border smoothly so T and T^{-1} map [0, 511]^2 strictly onto itself
    c512 = np.arange(512, dtype=np.float32)
    b_w = np.clip((np.minimum(c512, 511.0 - c512) - 4.0) / 12.0, 0.0, 1.0)
    b_w = b_w * b_w * (3.0 - 2.0 * b_w)
    u_512 *= (b_w[:, None] * b_w[None, :])[None]

    for _ in range(4):
        dmin_512, folds_512 = jacobian_min_and_folds(u_512 / 256.0)
        if dmin_512 >= cfg.min_forward_det_j and folds_512 == 0:
            break
        scale = max(0.3, (1.0 - cfg.min_forward_det_j) / max(1.0 - dmin_512, 1e-6) * 0.92)
        u_512 *= float(scale)
    dmin_512, folds_512 = jacobian_min_and_folds(u_512 / 256.0)
    if folds_512 > 0 or dmin_512 < 0.20:
        u_512 *= float(max(0.1, (1.0 - 0.42) / max(1.0 - dmin_512, 1e-6) * 0.90))

    meta = {
        "archetype": archetype,
        "bucket": bucket,
        "peak_px512": round(float(np.hypot(u_512[0], u_512[1]).max()), 3),
        "min_det_j": round(float(jacobian_min_and_folds(u_512 / 256.0)[0]), 4),
    }
    return u_512, dst_all, meta


def _bilinear_sample_f32(arr: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Exact float32 bilinear interpolation (avoids OpenCV cv2.remap's 1/32 fixed-point quantization)."""
    h, w = arr.shape[:2]
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    fx = px - x0
    fy = py - y0
    x0c = np.clip(x0, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    v00 = arr[y0c, x0c]
    v10 = arr[y0c, x1c]
    v01 = arr[y1c, x0c]
    v11 = arr[y1c, x1c]
    top = v00 + (v10 - v00) * fx
    bot = v01 + (v11 - v01) * fx
    return top + (bot - top) * fy


def invert_forward_field(u_512: np.ndarray, iters: int = 10, tol_px: float = 1e-3) -> tuple[np.ndarray, float]:
    """Exact 2x2 damped Newton inversion of `q = T(p) = p + u(p)` via 128^2 Newton + 512^2 refinement.

    Returns `(inv_disp_512, max_residual_px)` where `T_inv(q) = q + inv_disp_512(q)`.
    """
    h, w = u_512.shape[1:]
    if h >= 256 and w >= 256:
        # Solve 2x2 damped Newton at 128x128 (16x faster), upsample bicubic, then refine at full res
        gs = 128
        sx, sy = float(gs) / float(w), float(gs) / float(h)
        u_c = np.stack(
            [
                cv2.resize(u_512[0], (gs, gs), interpolation=cv2.INTER_AREA) * sx,
                cv2.resize(u_512[1], (gs, gs), interpolation=cv2.INTER_AREA) * sy,
            ],
            axis=0,
        ).astype(np.float32)
        inv_c, _ = invert_forward_field(u_c, iters=iters, tol_px=1e-4)
        inv_init = np.stack(
            [
                cv2.resize(inv_c[0], (w, h), interpolation=cv2.INTER_CUBIC) / sx,
                cv2.resize(inv_c[1], (w, h), interpolation=cv2.INTER_CUBIC) / sy,
            ],
            axis=0,
        ).astype(np.float32)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        px = np.clip(gx + inv_init[0], 0.0, w - 1.0)
        py = np.clip(gy + inv_init[1], 0.0, h - 1.0)
        ux = u_512[0].astype(np.float32)
        uy = u_512[1].astype(np.float32)
        for _ in range(4):
            u_at_p_x = _bilinear_sample_f32(ux, px, py)
            u_at_p_y = _bilinear_sample_f32(uy, px, py)
            rx = (px + u_at_p_x) - gx
            ry = (py + u_at_p_y) - gy
            if float(np.hypot(rx, ry).max()) < tol_px:
                break
            px = np.clip(px - rx, 0.0, w - 1.0)
            py = np.clip(py - ry, 0.0, h - 1.0)
        u_at_p_x = _bilinear_sample_f32(ux, px, py)
        u_at_p_y = _bilinear_sample_f32(uy, px, py)
        max_res = float(np.hypot((px + u_at_p_x) - gx, (py + u_at_p_y) - gy).max())
        return np.stack([px - gx, py - gy], axis=0).astype(np.float32), max_res

    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    ux = u_512[0].astype(np.float32)
    uy = u_512[1].astype(np.float32)

    dux_dx = np.gradient(ux, axis=1).astype(np.float32)
    dux_dy = np.gradient(ux, axis=0).astype(np.float32)
    duy_dx = np.gradient(uy, axis=1).astype(np.float32)
    duy_dy = np.gradient(uy, axis=0).astype(np.float32)

    px = np.clip(gx - ux, 0.0, w - 1.0)
    py = np.clip(gy - uy, 0.0, h - 1.0)
    max_res = float("inf")

    for it in range(max(1, iters)):
        u_at_p_x = _bilinear_sample_f32(ux, px, py)
        u_at_p_y = _bilinear_sample_f32(uy, px, py)
        rx = (px + u_at_p_x) - gx
        ry = (py + u_at_p_y) - gy
        max_res = float(np.hypot(rx, ry).max())
        if max_res < tol_px:
            break

        j00 = 1.0 + _bilinear_sample_f32(dux_dx, px, py)
        j01 = _bilinear_sample_f32(dux_dy, px, py)
        j10 = _bilinear_sample_f32(duy_dx, px, py)
        j11 = 1.0 + _bilinear_sample_f32(duy_dy, px, py)
        det = j00 * j11 - j01 * j10
        safe_det = np.where(np.abs(det) > 0.15, det, np.sign(det + 1e-6) * 0.15)
        step_x = (j11 * rx - j01 * ry) / safe_det
        step_y = (-j10 * rx + j00 * ry) / safe_det
        damp = 0.85 if it < 2 else 1.0
        px = np.clip(px - damp * step_x, 0.0, w - 1.0)
        py = np.clip(py - damp * step_y, 0.0, h - 1.0)

    u_at_p_x = _bilinear_sample_f32(ux, px, py)
    u_at_p_y = _bilinear_sample_f32(uy, px, py)
    max_res = float(np.hypot((px + u_at_p_x) - gx, (py + u_at_p_y) - gy).max())
    return np.stack([px - gx, py - gy], axis=0).astype(np.float32), max_res


def sample_field_at_points(field_2hw: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Exact float32 bilinearly sample `(2, H, W)` displacement field at `(N, 2)` `(x, y)` coordinates."""
    h, w = field_2hw.shape[1:]
    x = np.clip(pts[:, 0].astype(np.float32), 0.0, w - 1.0)
    y = np.clip(pts[:, 1].astype(np.float32), 0.0, h - 1.0)
    dx = _bilinear_sample_f32(field_2hw[0].astype(np.float32), x, y)
    dy = _bilinear_sample_f32(field_2hw[1].astype(np.float32), x, y)
    return np.stack([dx, dy], axis=1)


# ---------------------------------------------------------------------------
# Route 2: Pure-Math C² Curvature-Regularized Geometric Contour Smoother
# (Zero commercial model — analytical SPD banded solver + normal propagation)
# ---------------------------------------------------------------------------

def _solve_banded_1d(d_raw: np.ndarray, w_data: np.ndarray, lam1: float = 1.5, lam2: float = 10.0) -> np.ndarray:
    n = len(d_raw)
    if n < 4:
        return d_raw.copy()
    a = np.diag(w_data.astype(np.float64))
    d1 = np.zeros((n - 1, n), dtype=np.float64)
    for i in range(n - 1):
        d1[i, i] = -1.0
        d1[i, i + 1] = 1.0
    d2 = np.zeros((n - 2, n), dtype=np.float64)
    for i in range(n - 2):
        d2[i, i] = 1.0
        d2[i, i + 1] = -2.0
        d2[i, i + 2] = 1.0
    mat = a + lam1 * (d1.T @ d1) + lam2 * (d2.T @ d2)
    rhs = w_data.astype(np.float64) * d_raw.astype(np.float64)
    return np.linalg.solve(mat, rhs)


def solve_geometric_fluency_flow(
    lm194_512: np.ndarray,
    fg_512: np.ndarray,
    *,
    strength: float = 1.0,
) -> np.ndarray:
    """Pure-math C² curvature-regularized facial contour fluency flow (`(2, 512, 512)` half-canvas).

    Smooths visible bumpy/concave/convex cheek-temple-jaw contours toward an asymmetric
    outward-convex C² curve without altering inner facial organs or non-foreground regions.
    """
    pts = np.asarray(lm194_512, dtype=np.float64)
    d_l = float(np.linalg.norm(pts[109] - pts[54]))
    d_r = float(np.linalg.norm(pts[141] - pts[54]))
    yaw_ratio = d_l / max(d_r, 1e-6)
    yaw_vis_l = float(np.clip((yaw_ratio - 0.25) / 0.35, 0.0, 1.0))
    yaw_vis_r = float(np.clip((1.0 / max(yaw_ratio, 1e-6) - 0.25) / 0.35, 0.0, 1.0))

    bw = float(np.linalg.norm(pts[141] - pts[109]))
    if bw < 20.0:
        return np.zeros((2, 512, 512), dtype=np.float32)

    # Work at 64x64 for fast geometric propagation then bicubic upsample + feather
    gs = 64
    scale = gs / 512.0
    fg_128 = cv2.resize(fg_512.astype(np.float32), (gs, gs), interpolation=cv2.INTER_LINEAR)
    coords = np.linspace(0.5 / scale, 512.0 - 0.5 / scale, gs, dtype=np.float32)
    gx, gy = np.meshgrid(coords, coords)
    flow_128 = np.zeros((2, gs, gs), dtype=np.float32)

    for chain_idx, side_sign, yaw_w in (
        (LEFT_CHAIN_IDX, -1.0, yaw_vis_l),
        (RIGHT_CHAIN_IDX, +1.0, yaw_vis_r),
    ):
        if yaw_w < 0.05:
            continue
        raw = pts[chain_idx].copy()
        # Light binomial pre-denoise keeping endpoints
        for _ in range(3):
            prev = raw.copy()
            raw[1:-1] = 0.25 * prev[:-2] + 0.50 * prev[1:-1] + 0.25 * prev[2:]

        # Uniform arc-length resample to 41 stations
        seg = np.linalg.norm(np.diff(raw, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total_s = float(cum[-1])
        if total_s < 16.0:
            continue
        n_st = 41
        s_grid = np.linspace(0.0, total_s, n_st)
        st = np.column_stack([np.interp(s_grid, cum, raw[:, 0]), np.interp(s_grid, cum, raw[:, 1])])
        n_out = _chain_outward_normals(st, side_sign)

        # Zero-shrinkage Taubin smoothing (lam=+0.50, mu=-0.53) keeps smooth ovals intact
        ideal = st.copy()
        for _ in range(18):
            for lam in (0.50, -0.53):
                lap = 0.5 * (ideal[:-2] + ideal[2:]) - ideal[1:-1]
                ideal[1:-1] = ideal[1:-1] + lam * lap

        s_norm = np.linspace(0.0, 1.0, n_st)
        end_fade = np.clip(s_norm / 0.14, 0.0, 1.0)
        end_fade = end_fade * end_fade * (3.0 - 2.0 * end_fade)
        tail_fade = np.clip((1.0 - s_norm) / 0.14, 0.0, 1.0)
        tail_fade = tail_fade * tail_fade * (3.0 - 2.0 * tail_fade)
        fade = end_fade * tail_fade

        # Signed displacement with 0.6 px deadzone so natural smooth ovals stay quiet
        diff_nout = np.sum((st - ideal) * n_out, axis=1)
        diff_dead = np.sign(diff_nout) * np.maximum(np.abs(diff_nout) - 0.6, 0.0)
        d_raw = np.clip(diff_dead * 1.25 * strength * fade * yaw_w, -0.042 * bw, 0.048 * bw)
        d_raw[0] = 0.0
        d_raw[-1] = 0.0
        w_data = 0.25 + 0.75 * fade
        w_data[0] = 1e6
        w_data[-1] = 1e6
        d_sol = _solve_banded_1d(d_raw, w_data, lam1=1.5, lam2=10.0) * fade
        d_sol = np.clip(d_sol, -0.042 * bw, 0.048 * bw)

        # Closest segment projection on 128x128 grid
        px_a = st[:-1]  # (S, 2)
        px_b = st[1:]
        ab = px_b - px_a
        ab2 = np.sum(ab * ab, axis=1).clip(min=1e-4)  # (S,)

        # Vectorized distance to 40 segments: grid (128, 128) -> (16384, 1, 2)
        pts_grid = np.stack([gx.ravel(), gy.ravel()], axis=1)[:, None, :]  # (M, 1, 2)
        t = np.sum((pts_grid - px_a[None]) * ab[None], axis=2) / ab2[None]
        t = np.clip(t, 0.0, 1.0)
        proj = px_a[None] + t[:, :, None] * ab[None]
        dist2 = np.sum((pts_grid - proj) ** 2, axis=2)
        best_seg = np.argmin(dist2, axis=1)
        m_idx = np.arange(len(best_seg))
        best_t = t[m_idx, best_seg]
        best_proj = proj[m_idx, best_seg]

        d_s = d_sol[best_seg] + (d_sol[best_seg + 1] - d_sol[best_seg]) * best_t
        nx = n_out[best_seg, 0] + (n_out[best_seg + 1, 0] - n_out[best_seg, 0]) * best_t
        ny = n_out[best_seg, 1] + (n_out[best_seg + 1, 1] - n_out[best_seg, 1]) * best_t
        nlen = np.hypot(nx, ny).clip(min=1e-5)
        nox, noy = nx / nlen, ny / nlen

        # Signed inward distance along -n_out
        dist_in = -((pts_grid[:, 0, 0] - best_proj[:, 0]) * nox + (pts_grid[:, 0, 1] - best_proj[:, 1]) * noy)
        span = 0.42 * bw
        r_in = 0.50 * span
        r_out = np.where(d_s < 0.0, 0.44 * span, 0.32 * span)
        u_dist = np.where(dist_in >= 0.0, np.clip(dist_in / r_in, 0.0, 1.0), np.clip(-dist_in / r_out, 0.0, 1.0))
        c = 0.5 * (1.0 + np.cos(math.pi * u_dist))
        w_r = c * c

        vx = (d_s * w_r * nox).reshape(gs, gs)
        vy = (d_s * w_r * noy).reshape(gs, gs)
        flow_128[0] += vx
        flow_128[1] += vy

    # Gate smoothly by foreground & inner-organ protection on 128x128
    env_128 = _contour_support_envelope_grid(pts, grid_size=gs)
    fg_soft = cv2.GaussianBlur((fg_128 > 0.15).astype(np.float32), (0, 0), sigmaX=1.5)
    flow_128 *= (env_128 * np.clip(fg_soft * 1.3, 0.0, 1.0))[None]

    flow_512 = np.stack(
        [
            cv2.resize(flow_128[0], (512, 512), interpolation=cv2.INTER_CUBIC),
            cv2.resize(flow_128[1], (512, 512), interpolation=cv2.INTER_CUBIC),
        ],
        axis=0,
    ).astype(np.float32) / 256.0
    for _ in range(4):
        dmin_r2, folds_r2 = jacobian_min_and_folds(flow_512)
        if dmin_r2 >= 0.42 and folds_r2 == 0:
            break
        flow_512 *= float(max(0.25, (1.0 - 0.42) / max(1.0 - dmin_r2, 1e-6) * 0.92))
    return flow_512
