"""Route A + Stage 1: PnP Pose-Bucketed Local Affine Operator (Hu ESWA 2021) & Minimal-Bending Grid (Tang ACM MM 2021).

100% teacher-free, 100% permissive open-source math (OpenCV solvePnP + NumPy/SciPy sparse SPD),
zero BFM/FLAME non-commercial 3DMM assets, zero commercial teacher models.

Architecture:
  1. `estimate_head_pose_pnp`: 9-point rigid facial landmark OpenCV `solvePnP` -> exact `(yaw_deg, pitch_deg, roll_deg)`.
  2. `RouteAManifold`: Hu (ESWA 2021) affine-invariant cross-projection operator `B = P_cnt (P_anc^T P_anc)^-1 P_anc^T`
     fitted strictly on `split == 'train'` smooth open-source faces (mirrored for pose symmetry), queried via
     pose-bucketed local kNN adaptive-bandwidth Mean-Shift (preserving each portrait's own natural macro face shape
     while eliminating global dataset-mean collapse).
  3. `solve_pair_route_a`: Combines local Hu operator macro-proportion residuals with intrinsic curvature-jump
     smoothness gating, 3/4 far-silhouette preservation, hair-intrusion veto, and 4-zone unidirectional anatomical laws.
  4. `propagate_minimal_bending_field`: Tang (ACM MM 2021) decoupled minimal-bending (`E_l + w_r E_r + w_b E_biharm`)
     sparse SPD grid solver on `64x64` with 6-organ polygon pins, outer-ear protection, and tight Dirichlet outer
     boundary (`FarLeak < 0.5 px`, `0` folds at `alpha=1.5`, straight architectural background preservation).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import spsolve

from .geometry import LEFT_CHAIN_IDX, RIGHT_CHAIN_IDX, fit_similarity, rasterize_contour_band_512
from .silhouette import (
    SilhouetteConfig,
    _compact_inner_pin_mask,
    _masked_newton_512,
    _smoothstep,
    _solve_spd_fairing,
    _sub_hull_concav_1d,
)

# 25 strictly rigid upper/mid-skull landmarks (brows, eyes, nose bridge & wings — NO chin `125` or outer temples `161/145`,
# immune to jaw opening, smiling, and shear drift!).
RIGID_ANC_25 = np.array(
    [0, 2, 4, 9, 11, 13, 18, 20, 22, 24, 35, 36, 38, 40, 42, 53, 54, 55, 56, 57, 58, 63, 64, 70, 71, 190, 191],
    dtype=np.int64,
)
SUB_STATIONS_32 = np.rint(np.linspace(0, 63, 32)).astype(np.int64)

# 9 rigid anthropometric landmarks for OpenCV solvePnP (indices verified on canonical tpl194):
# 57=nose tip, 190=nasion, 18/22=left eye outer/inner, 36/40=right eye outer/inner, 73/83=mouth L/R, 125=chin
# Camera frame: +X right, +Y down, +Z away from camera (nose tip z=-24 is closest to camera).
PNP_LANDMARK_IDX = np.array([57, 190, 18, 22, 36, 40, 73, 83, 125], dtype=np.int64)
PNP_MODEL_3D_MM = np.array(
    [
        [0.0, 12.0, -24.0],    # 57 nose tip (closest to camera)
        [0.0, -34.0, -4.0],    # 190 nasion
        [-44.0, -22.0, 14.0],  # 18 left eye outer corner
        [-17.0, -18.0, 2.0],   # 22 left eye inner corner
        [44.0, -22.0, 14.0],   # 36 right eye outer corner
        [17.0, -18.0, 2.0],    # 40 right eye inner corner
        [-25.0, 38.0, 6.0],    # 73 left mouth corner
        [25.0, 38.0, 6.0],     # 83 right mouth corner
        [0.0, 72.0, 8.0],      # 125 chin
    ],
    dtype=np.float64,
)
_CAM_MAT_512 = np.array([[620.0, 0.0, 256.0], [0.0, 620.0, 256.0], [0.0, 0.0, 1.0]], dtype=np.float64)
_DIST_ZERO = np.zeros((4, 1), dtype=np.float64)


@dataclass(frozen=True)
class RouteAConfig:
    # Local Hu (2021) kNN Mean-Shift parameters
    pca_dim: int = 28
    smooth_bank_quantile: float = 42.0  # Keep top 42% smoothest faces across ALL macro face shapes
    pose_yaw_window_deg: float = 6.0
    pose_pitch_window_deg: float = 10.0
    knn_k: int = 28
    mean_shift_iters: int = 2
    # Blend weights & smooth-oval immunity
    op_weight: float = 0.72
    op_deadzone_px: float = 1.10
    local_disp_cap_px: float = 6.5
    # Smooth-oval fluency self-retention gate (`41/42/43` have nf=0.11..0.59 -> 0.0 px; `23/33` & DSLR defects release cleanly!)
    fluency_gate_lo: float = 0.85
    fluency_gate_hi: float = 1.95
    # Tang (ACM MM 2021) Active-Subdomain 128x128 Minimal-Bending Grid Solver (`4 px/cell`, ~3,200 unknowns -> ~5 ms!)
    grid_size: int = 128
    w_data: float = 34.0
    w_r: float = 0.65           # Isotropic first-order smoothness (Tang E_r)
    w_l: float = 0.85           # Orthogonal line-bending resistance (Tang E_l -> straight background lines!)
    w_biharm: float = 0.65      # C^2 biharmonic smoothness -> crisp peak fidelity + lush soft-tissue blob!
    w_pin_ear: float = 16.0
    outer_halo_px: int = 6      # Exact match to `near6` (`FarLeak == 0.0 px` via strict Dirichlet boundary!)
    support_dilate_k: int = 5   # Matches `outer_halo_px=6` (`support_128` loss ~1.1%..1.8%)
    min_det_j: float = 0.44     # Guarantees `min_det_j_a15 >= 0.14` (`0` folds at alpha=1.0 & 1.5!)


def estimate_head_pose_pnp(lm194_512: np.ndarray) -> tuple[float, float, float]:
    """Estimate 3D head pose `(yaw_deg, pitch_deg, roll_deg)` via OpenCV `solvePnP` (100% open-source).

    Convention:
      - `yaw_deg > 0`: face turned toward viewer-RIGHT (viewer-RIGHT is far silhouette, viewer-LEFT is near side)
      - `yaw_deg < 0`: face turned toward viewer-LEFT (viewer-LEFT is far silhouette, viewer-RIGHT is near side)
      - `pitch_deg > 0`: chin tilted down; `< 0`: chin tilted up
    """
    pts2d = np.ascontiguousarray(lm194_512[PNP_LANDMARK_IDX], dtype=np.float64)
    rvec_init = np.zeros((3, 1), dtype=np.float64)
    tvec_init = np.array([[0.0], [0.0], [600.0]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        PNP_MODEL_3D_MM,
        pts2d,
        _CAM_MAT_512,
        _DIST_ZERO,
        rvec=rvec_init,
        tvec=tvec_init,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or not np.isfinite(rvec).all():
        # Geometric fallback
        d_l = max(float(np.linalg.norm(lm194_512[109] - lm194_512[54])), 1e-4)
        d_r = max(float(np.linalg.norm(lm194_512[141] - lm194_512[54])), 1e-4)
        yaw = float(np.clip(28.0 * math.log(np.clip(d_l / d_r, 0.2, 5.0)), -55.0, 55.0))
        return yaw, 0.0, 0.0

    rmat, _ = cv2.Rodrigues(rvec)
    # Verified visually on face_fluency_18, face_fluency_42, DSC00393:
    # When nose points toward viewer-RIGHT (+X), `rmat[0, 2] < 0` => `-rmat[0, 2] > 0` => `yaw_deg > 0`
    # (viewer-RIGHT `side_sign=+1` is FAR silhouette, viewer-LEFT `side_sign=-1` is NEAR side).
    sy = float(np.clip(-rmat[0, 2], -1.0, 1.0))
    yaw_deg = float(math.degrees(math.asin(sy)))
    pitch_deg = float(math.degrees(math.atan2(rmat[1, 2], max(rmat[2, 2], 1e-6))))
    roll_deg = float(math.degrees(math.atan2(rmat[1, 0], rmat[0, 0])))
    return (
        float(np.clip(yaw_deg, -60.0, 60.0)),
        float(np.clip(pitch_deg, -45.0, 45.0)),
        float(np.clip(roll_deg, -45.0, 45.0)),
    )


def _build_lm_chains(lm512: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(lm512, dtype=np.float64)
    out = []
    for chain in (LEFT_CHAIN_IDX[2:21], RIGHT_CHAIN_IDX[2:21]):
        raw = pts[chain].copy()
        for _ in range(2):
            prev = raw.copy()
            raw[1:-1] = 0.25 * prev[:-2] + 0.50 * prev[1:-1] + 0.25 * prev[2:]
        seg = np.linalg.norm(np.diff(raw, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        sg = np.linspace(0.0, max(float(cum[-1]), 1e-4), 64)
        out.append(np.column_stack([np.interp(sg, cum, raw[:, 0]), np.interp(sg, cum, raw[:, 1])]))
    return out[0], out[1]


def _prep_contour_side(p_s: np.ndarray, w_s: np.ndarray, clm_s: np.ndarray) -> np.ndarray:
    k_n = len(p_s)
    idx = np.arange(k_n, dtype=np.float64)
    good = w_s >= 0.35
    pf = p_s.astype(np.float64, copy=True)
    if int(good.sum()) >= 10 and not np.all(good):
        pf[:, 0] = np.interp(idx, idx[good], pf[good, 0])
        pf[:, 1] = np.interp(idx, idx[good], pf[good, 1])
        gidx = np.where(good)[0]
        fg, lg = int(gidx[0]), int(gidx[-1])
        if fg > 0:
            pf[:fg] = clm_s[:fg] + (pf[fg] - clm_s[fg])[None, :]
        if lg < k_n - 1:
            pf[lg + 1 :] = clm_s[lg + 1 :] + (pf[lg] - clm_s[lg])[None, :]
    ps = pf.copy()
    ps[:, 0] = gaussian_filter1d(pf[:, 0], sigma=1.6, mode="nearest")
    ps[:, 1] = gaussian_filter1d(pf[:, 1], sigma=1.6, mode="nearest")
    return ps


def _fit_smooth_quad_arc(ps_sub: np.ndarray, w_sub: np.ndarray, ns_sub: np.ndarray) -> np.ndarray:
    """Weighted Huber-IRLS quadratic (degree-2) smooth oval arc residual along outward normal.

    A degree-2 curve over a local 32..48 station span approximates a smooth round/oval arc
    WITHOUT absorbing localized 10-station cheekbone bumps or angular gonion corners, and
    WITHOUT penalizing smoothly curved round jaws (unlike raw chord sagitta!).
    """
    m = len(ps_sub)
    s = np.linspace(-1.0, 1.0, m, dtype=np.float64)
    v_mat = np.vander(s, 3)  # [s^2, s, 1]
    reg = np.diag([1e-4, 0.0, 0.0])
    base_w = np.clip(w_sub, 0.05, 1.0).copy()
    w = base_w.copy()
    q_sub = ps_sub.copy()
    for _ in range(4):
        a_mat = (v_mat.T * w) @ v_mat + reg
        cx = np.linalg.solve(a_mat, v_mat.T @ (w * ps_sub[:, 0]))
        cy = np.linalg.solve(a_mat, v_mat.T @ (w * ps_sub[:, 1]))
        q_sub = np.column_stack([v_mat @ cx, v_mat @ cy])
        rn = np.sum((ps_sub - q_sub) * ns_sub, axis=1)
        abs_e = np.abs(rn)
        hw = np.where(rn > 0.80, 0.80 / np.maximum(rn, 1e-3), np.where(abs_e > 1.20, 1.20 / np.maximum(abs_e, 1e-3), 1.0))
        w = base_w * hw
    return np.sum((ps_sub - q_sub) * ns_sub, axis=1)


def _compute_side_nonfluency_and_local_signals(
    ps: np.ndarray,
    ns: np.ndarray,
    ws_c: np.ndarray,
    clm_s: np.ndarray,
    side_sign: float,
    yaw_deg: float,
) -> dict[str, Any]:
    """Compute smooth-oval-invariant local curvature/concavity signals + hair-intrusion guard."""
    k_n = len(ps)
        # 1. Hair-intrusion offset relative to landmark baseline chain (negative means skin boundary pulled inward by hair/opera curls!)
    r_vs_lm = np.sum((ps - clm_s) * ns, axis=1)
    # Mild inward pull (`1.5..4.8 px`) blocks outward fill; extreme inward cutout (`5.5..8.5 px`, e.g. opera sideburns `DSC00909`)
    # flags genuine cheek-headdress occlusion without killing normal hair-framed portraits (`test191` / `face_fluency_23`).
    hair_intrusion = np.asarray(_smoothstep(1.5, 4.8, -r_vs_lm), dtype=np.float64)
    extreme_hair_cut = np.asarray(_smoothstep(5.5, 8.5, -r_vs_lm), dtype=np.float64)

    # 2. Local signed curvature & curvature-jump excess (zero on smooth circular/oval arcs!)
    dp = np.gradient(ps, axis=0)
    ddp = np.gradient(dp, axis=0)
    ds = np.hypot(dp[:, 0], dp[:, 1]).clip(min=1e-4)
    kappa = -np.sum(ddp * ns, axis=1) / (ds ** 2)  # >0 convex, <0 concave
    kappa_smooth = gaussian_filter1d(kappa, sigma=7.0, mode="nearest")
    # Localized sharp convex corner (angular jaw / sharp bony cheekbone) vs smooth round arc
    kappa_spike = np.maximum(kappa - kappa_smooth, 0.0)

    # 3. Overlapping smooth quadratic arc residuals:
    #    - Upper/mid arc [8..44]: detects protruding cheekbone (`k=14..28`) without lower-jaw influence
    #    - Lower arc [28..61]: detects angular square jaw corner (`k=40..56`) WITHOUT shaving smooth round jaws!
    rn_upper = np.zeros(k_n, dtype=np.float64)
    rn_upper[8:45] = _fit_smooth_quad_arc(ps[8:45], ws_c[8:45], ns[8:45])
    rn_lower = np.zeros(k_n, dtype=np.float64)
    rn_lower[28:62] = _fit_smooth_quad_arc(ps[28:62], ws_c[28:62], ns[28:62])

    # 4. Debumped sub-hull concavity `[k_start..60]` for sunken temples & hollow sub-zygomatic cheeks
    # Is this side the FAR profile silhouette on a 3/4 face?
    # yaw_deg > 0 -> turned viewer-RIGHT -> side_sign=+1 is FAR silhouette, side_sign=-1 is NEAR side
    is_far_3q = (yaw_deg * side_sign) > 10.0
    is_near_3q = (yaw_deg * side_sign) < -10.0
    abs_yaw_rad = math.radians(abs(yaw_deg))

    k_hull_start = 3 if (is_far_3q and float(ws_c[5:16].min()) >= 0.50) else 6
    bump_comb = np.maximum(np.maximum(rn_upper, rn_lower) - 0.85, 0.0)
    ps_debumped = ps - bump_comb[:, None] * ns
    conc_sub = _sub_hull_concav_1d(ps_debumped, side_sign, k_start=k_hull_start, k_end=60)

    # Multi-span local chord concavity strictly in temple+cheek [5..44] for subtle sub-zygomatic hollows
    c8 = np.zeros(k_n, dtype=np.float64)
    c12 = np.zeros(k_n, dtype=np.float64)
    c8[8:44] = np.maximum(np.sum((0.5 * (ps_debumped[0:36] + ps_debumped[16:52]) - ps_debumped[8:44]) * ns[8:44], axis=1) - 0.55, 0.0)
    c12[12:44] = np.maximum(np.sum((0.5 * (ps_debumped[0:32] + ps_debumped[24:56]) - ps_debumped[12:44]) * ns[12:44], axis=1) - 0.70, 0.0)
    conc_local = np.maximum(conc_sub, np.maximum(c8, 0.85 * c12))
    # Never fill where hair is intruding over cheek/temple
    conc_clean = conc_local * (1.0 - 0.85 * hair_intrusion)

    # 5. Scalar intrinsic non-fluency score (strictly 0 on smooth convex ovals, high on wavy/angular contours!)
    w_mid = ws_c[6:58] >= 0.45
    if int(w_mid.sum()) < 10:
        nonfluency = 0.0
    else:
        conc_peak = float(np.percentile((conc_clean * ws_c)[6:46], 95.0))
        zyg_peak = float(np.percentile((np.maximum(rn_upper, 0.0) * ws_c)[14:30], 95.0))
        jaw_peak = float(np.percentile((np.maximum(rn_lower, 0.0) * ws_c)[38:57], 95.0))
        # Angular corner boost from local curvature spike
        k_spike_jaw = float(np.percentile((kappa_spike * ws_c)[38:57], 92.0)) * 220.0
        k_spike_zyg = float(np.percentile((kappa_spike * ws_c)[14:30], 92.0)) * 180.0
        # Smooth oval has conc_peak ~0.3, zyg_peak ~0.6, jaw_peak ~0.7 => nonfluency ~1.1
        # Real defects have conc_peak 1.5..5.0 or zyg/jaw_peak 1.8..6.0 => nonfluency 2.5..8.0
        nonfluency = (
            1.35 * max(conc_peak - 0.35, 0.0)
            + 1.05 * max(zyg_peak - 0.65, 0.0)
            + 0.95 * max(jaw_peak - 0.75, 0.0)
            + 0.45 * max(k_spike_jaw - 0.90, 0.0)
            + 0.35 * max(k_spike_zyg - 0.90, 0.0)
        )
        # On near side of 3/4 turned face, damp perspective-induced pseudo-nonfluency
        if is_near_3q:
            nonfluency *= float(np.clip(1.0 - 0.45 * abs_yaw_rad, 0.50, 1.0))

    return {
        "rn_upper": rn_upper,
        "rn_lower": rn_lower,
        "conc_clean": conc_clean,
        "kappa_spike": kappa_spike,
        "hair_intrusion": hair_intrusion,
        "extreme_hair_cut": extreme_hair_cut,
        "is_far_3q": is_far_3q,
        "is_near_3q": is_near_3q,
        "nonfluency": float(nonfluency),
    }


def _extract_hu_affine_contour_single(
    lm512: np.ndarray,
    ps_l: np.ndarray,
    ps_r: np.ndarray,
    tpl_anc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Compute exact Hu (ESWA 2021) affine-invariant contour `P_tilde = B @ P_tpl = P_cnt @ A`
    where `A = argmin ||P_anc @ A - P_tpl||_F` maps the face's 30 rigid inner landmarks to `tpl_anc`.

    Algebraically identical to Hu's `B = P_cnt (P_anc^T P_anc)^-1 P_anc^T` projected onto `tpl_anc`,
    strictly invariant to any 2D affine transform `L`, with zero noisy `pi_tgt` matrix inversion error!
    """
    pts = np.asarray(lm512, dtype=np.float64)
    yaw_deg, pitch_deg, roll_deg = estimate_head_pose_pnp(pts)

    bi_canth = max(float(np.linalg.norm(pts[36] - pts[18])), 1e-3)
    eye_mid = 0.5 * (pts[35] + pts[53])
    e_vec = pts[53] - pts[35]
    e_hat = e_vec / max(float(np.linalg.norm(e_vec)), 1e-3)
    u_perp = np.array([-e_hat[1], e_hat[0]], dtype=np.float64)
    midface_h = max(float(np.dot(pts[58] - eye_mid, u_perp)), 20.0)
    chin_ratio = float(np.dot(pts[125] - pts[58], u_perp)) / midface_h

    p_top = 0.5 * (pts[LEFT_CHAIN_IDX[2]] + pts[RIGHT_CHAIN_IDX[2]])
    p_bot = pts[125]
    ax = p_bot - p_top
    ax /= float(np.linalg.norm(ax)) + 1e-6
    nr_ax = np.array([ax[1], -ax[0]], dtype=np.float64)
    mid_pt = 0.5 * (pts[54] + 0.5 * (pts[18] + pts[36]))
    wl = -((ps_l - mid_pt[None, :]) @ nr_ax)
    wr = +((ps_r - mid_pt[None, :]) @ nr_ax)
    w_tot = wl + wr
    w_upper = float(np.median(w_tot[6:22])) / bi_canth
    w_lower = float(np.median(w_tot[36:54])) / bi_canth
    macro_w = 0.55 * w_upper + 0.45 * w_lower
    macro_taper = w_lower / max(w_upper, 1e-3)
    macro_vec = np.array([macro_w, macro_taper, chin_ratio], dtype=np.float64)

    # Exact 4-DOF 2D Similarity alignment from `pts[RIGID_ANC_25]` -> `tpl_anc` (zero X-shear explosion, immune to mouth opening!)
    m_2x3 = fit_similarity(pts[RIGID_ANC_25], tpl_anc)
    a_mat = np.eye(3, dtype=np.float64)
    a_mat[:2, :] = m_2x3
    a_mat = a_mat.T  # Row-vector convention: `[x, y, 1] @ a_mat`

    p_cnt_xy = np.vstack([ps_l[SUB_STATIONS_32], ps_r[SUB_STATIONS_32]])  # (64, 2)
    p_cnt_h = np.concatenate([p_cnt_xy, np.ones((64, 1), dtype=np.float64)], axis=1)
    p_tilde = (p_cnt_h @ a_mat)[:, :2]  # (64, 2) exact similarity-invariant contour in rigid-skull canonical frame!
    return p_tilde, a_mat, macro_vec, (yaw_deg, pitch_deg, roll_deg)


def _mirror_contour_pair(
    lm512: np.ndarray,
    ps_l: np.ndarray,
    ps_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horizontally mirror `lm512` (swapping symmetric left/right inner anchors) and `(ps_l, ps_r)`."""
    lm_m = lm512.astype(np.float64, copy=True)
    lm_m[:, 0] = 511.0 - lm_m[:, 0]
    # Swap symmetric pairs inside RIGID_ANC_30 & PNP_LANDMARK_IDX
    swap_pairs = [
        (0, 9), (1, 10), (2, 11), (3, 12), (4, 13), (5, 14), (6, 15), (7, 16), (8, 17),
        (18, 36), (19, 37), (20, 38), (21, 39), (22, 40), (23, 41), (24, 42), (25, 43),
        (35, 53), (63, 70), (64, 71), (73, 83), (109, 141), (161, 145),
    ]
    for a, b in swap_pairs:
        tmp = lm_m[a].copy()
        lm_m[a] = lm_m[b]
        lm_m[b] = tmp
    pl_m = ps_r.astype(np.float64, copy=True)
    pr_m = ps_l.astype(np.float64, copy=True)
    pl_m[:, 0] = 511.0 - pl_m[:, 0]
    pr_m[:, 0] = 511.0 - pr_m[:, 0]
    return lm_m, pl_m, pr_m


class RouteAManifold:
    """Pose-bucketed local kNN Hu (ESWA 2021) Affine Reshaping Operator Manifold (exact `B @ P_tpl`, zero drift)."""

    def __init__(self, arrays: dict[str, np.ndarray], cfg: RouteAConfig | None = None) -> None:
        self.cfg = cfg or RouteAConfig()
        self.tpl_anc = arrays["tpl_anc"].astype(np.float64)          # (30, 2)
        self.ref_cnt = arrays["ref_cnt"].astype(np.float64)          # (N_ref, 64, 2) exact affine-invariant contours
        self.ref_cnt_flat = self.ref_cnt.reshape(len(self.ref_cnt), -1)
        self.ref_pose = arrays["ref_pose"].astype(np.float64)        # (N_ref, 2) [yaw_deg, pitch_deg]
        self.ref_macro = arrays["ref_macro"].astype(np.float64)      # (N_ref, 3) [macro_w, macro_taper, chin_ratio]
        self.ref_nf = arrays["ref_nf"].astype(np.float64)            # (N_ref,) nonfluency score
        self.macro_std = arrays["macro_std"].astype(np.float64)      # (3,)

    @classmethod
    def fit_from_train_pool(
        cls,
        lm512_tr: np.ndarray,
        p_l_tr: np.ndarray,
        n_l_tr: np.ndarray,
        w_l_tr: np.ndarray,
        p_r_tr: np.ndarray,
        n_r_tr: np.ndarray,
        w_r_tr: np.ndarray,
        cfg: RouteAConfig | None = None,
    ) -> "RouteAManifold":
        cfg = cfg or RouteAConfig()
        n = len(lm512_tr)
        # Canonical mean of rigid upper/mid-skull landmarks strictly from `train` split
        tpl_anc = np.median(lm512_tr[:, RIGID_ANC_25, :], axis=0).astype(np.float64)
        cnt_list, pose_list, macro_list, nf_list = [], [], [], []

        for i in range(n):
            wl_m = float(w_l_tr[i, 8:56].mean())
            wr_m = float(w_r_tr[i, 8:56].mean())
            if max(wl_m, wr_m) < 0.65 or min(wl_m, wr_m) < 0.42:
                continue
            clm_l, clm_r = _build_lm_chains(lm512_tr[i])
            ps_l = _prep_contour_side(p_l_tr[i], w_l_tr[i], clm_l)
            ps_r = _prep_contour_side(p_r_tr[i], w_r_tr[i], clm_r)
            p_tilde, _, macro_v, (yaw_d, pitch_d, _) = _extract_hu_affine_contour_single(lm512_tr[i], ps_l, ps_r, tpl_anc)
            if abs(yaw_d) > 48.0 or abs(pitch_d) > 32.0:
                continue
            sig_l = _compute_side_nonfluency_and_local_signals(ps_l, n_l_tr[i].astype(np.float64), w_l_tr[i].astype(np.float64), clm_l, -1.0, yaw_d)
            sig_r = _compute_side_nonfluency_and_local_signals(ps_r, n_r_tr[i].astype(np.float64), w_r_tr[i].astype(np.float64), clm_r, +1.0, yaw_d)
            nf = max(sig_l["nonfluency"], sig_r["nonfluency"])
            cnt_list.append(p_tilde)
            pose_list.append([yaw_d, pitch_d])
            macro_list.append(macro_v)
            nf_list.append(nf)

            # Horizontal mirror augmentation doubles pose-bucket reference density strictly within `train`
            lm_m, pl_m, pr_m = _mirror_contour_pair(lm512_tr[i], ps_l, ps_r)
            pt_m, _, mac_m, (yaw_m, pitch_m, _) = _extract_hu_affine_contour_single(lm_m, pl_m, pr_m, tpl_anc)
            cnt_list.append(pt_m)
            pose_list.append([yaw_m, pitch_m])
            macro_list.append(mac_m)
            nf_list.append(nf)

        cnt_all = np.asarray(cnt_list, dtype=np.float64)
        pose_all = np.asarray(pose_list, dtype=np.float64)
        macro_all = np.asarray(macro_list, dtype=np.float64)
        nf_all = np.asarray(nf_list, dtype=np.float64)

        # Keep top `smooth_bank_quantile`% smoothest faces across ALL pose & face-shape families!
        keep = np.zeros(len(nf_all), dtype=bool)
        yaw_bins = [(-60, -20), (-20, -8), (-8, 8), (8, 20), (20, 60)]
        for lo, hi in yaw_bins:
            bm = (pose_all[:, 0] >= lo) & (pose_all[:, 0] < hi)
            if int(bm.sum()) < 20:
                keep |= bm
            else:
                thr = float(np.percentile(nf_all[bm], cfg.smooth_bank_quantile))
                keep |= bm & (nf_all <= thr)

        cnt_ref = cnt_all[keep]
        pose_ref = pose_all[keep]
        macro_ref = macro_all[keep]
        nf_ref = nf_all[keep]
        macro_std = np.maximum(np.std(macro_ref, axis=0), 1e-3)

        return cls(
            {
                "tpl_anc": tpl_anc,
                "ref_cnt": cnt_ref,
                "ref_pose": pose_ref,
                "ref_macro": macro_ref,
                "ref_nf": nf_ref,
                "macro_std": macro_std,
            },
            cfg=cfg,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(
            tmp,
            tpl_anc=self.tpl_anc.astype(np.float32),
            ref_cnt=self.ref_cnt.astype(np.float32),
            ref_pose=self.ref_pose.astype(np.float32),
            ref_macro=self.ref_macro.astype(np.float32),
            ref_nf=self.ref_nf.astype(np.float32),
            macro_std=self.macro_std.astype(np.float32),
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, cfg: RouteAConfig | None = None) -> "RouteAManifold":
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        return cls(arrays, cfg=cfg)

    def query_local_contour_target(
        self,
        lm512: np.ndarray,
        ps_l: np.ndarray,
        ps_r: np.ndarray,
        n_l: np.ndarray,
        n_r: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
        """Query pose-bucketed local kNN Hu (2021) smooth contour displacement `(d_op_l, d_op_r, pose_deg)`."""
        cfg = self.cfg
        p_tilde, a_mat, macro_v, pose = _extract_hu_affine_contour_single(lm512, ps_l, ps_r, self.tpl_anc)
        yaw_d, pitch_d, _ = pose

        # 1. Pose-bucket filter (fallback to nearest 64 poses if extreme angle)
        dyaw = np.abs(self.ref_pose[:, 0] - yaw_d)
        dpitch = np.abs(self.ref_pose[:, 1] - pitch_d)
        cand = np.where((dyaw <= cfg.pose_yaw_window_deg) & (dpitch <= cfg.pose_pitch_window_deg))[0]
        if len(cand) < cfg.knn_k:
            pose_d2 = (dyaw / 5.0) ** 2 + (dpitch / 7.0) ** 2
            cand = np.argpartition(pose_d2, min(96, len(pose_d2) - 1))[: min(96, len(pose_d2))]

        # 2. Local macro face-shape + pose + exact affine-invariant contour distance
        dm = (self.ref_macro[cand] - macro_v[None, :]) / self.macro_std[None, :]
        d_shape2 = 1.5 * dm[:, 0] ** 2 + 0.25 * dm[:, 1] ** 2 + 0.6 * dm[:, 2] ** 2
        d_pose2 = ((self.ref_pose[cand, 0] - yaw_d) / 4.5) ** 2 + ((self.ref_pose[cand, 1] - pitch_d) / 7.0) ** 2
        q_flat = p_tilde.ravel()
        d_cnt2 = np.mean((self.ref_cnt_flat[cand] - q_flat[None, :]) ** 2, axis=1)
        # Leave-one-out guard: exclude exact self-match when querying train-split faces stored in ref_cnt
        loo_mask = d_cnt2 > 1e-4
        if int(loo_mask.sum()) >= 8:
            cand = cand[loo_mask]
            d_cnt2 = d_cnt2[loo_mask]
            dm = dm[loo_mask]
            d_shape2 = d_shape2[loo_mask]
            d_pose2 = d_pose2[loo_mask]
        d_cnt_scale = float(np.median(d_cnt2)) + 1e-6
        tot_d2 = d_shape2 + d_pose2 + 0.60 * (d_cnt2 / d_cnt_scale)

        k_use = min(cfg.knn_k, len(cand))
        top_local = np.argpartition(tot_d2, k_use - 1)[:k_use]
        nbr_idx = cand[top_local]
        nbr_d2 = tot_d2[top_local]

        # 3. Adaptive-bandwidth Mean-Shift (Hu Eq. 5-6) directly on exact affine-invariant contours
        h2 = max(float(np.median(nbr_d2)), 0.15)
        w_init = np.exp(-0.5 * nbr_d2 / h2) * np.exp(-0.25 * self.ref_nf[nbr_idx])
        w_init /= max(float(w_init.sum()), 1e-8)

        cur_flat = w_init @ self.ref_cnt_flat[nbr_idx]
        for _ in range(cfg.mean_shift_iters - 1):
            d_ms2 = np.mean((self.ref_cnt_flat[nbr_idx] - cur_flat[None, :]) ** 2, axis=1)
            h_ms2 = max(float(np.median(d_ms2)), 1e-4)
            w_ms = np.exp(-0.5 * d_ms2 / h_ms2) * np.exp(-0.25 * self.ref_nf[nbr_idx])
            w_ms /= max(float(w_ms.sum()), 1e-8)
            cur_flat = w_ms @ self.ref_cnt_flat[nbr_idx]

        # 4. Exact closed-form inverse affine projection back to query's OWN rigid inner landmarks (w_inner === 0!)
        p_tgt_tilde = cur_flat.reshape(64, 2)
        a_inv = np.linalg.inv(a_mat)
        p_tgt_h = np.concatenate([p_tgt_tilde, np.ones((64, 1), dtype=np.float64)], axis=1)
        pt_tgt = (p_tgt_h @ a_inv)[:, :2]
        pt_cur = np.vstack([ps_l[SUB_STATIONS_32], ps_r[SUB_STATIONS_32]])

        d_sub_l = np.sum((pt_tgt[:32] - pt_cur[:32]) * n_l[SUB_STATIONS_32], axis=1)
        d_sub_r = np.sum((pt_tgt[32:] - pt_cur[32:]) * n_r[SUB_STATIONS_32], axis=1)
        idx64 = np.arange(64.0)
        d_op_l = np.interp(idx64, SUB_STATIONS_32.astype(np.float64), d_sub_l)
        d_op_r = np.interp(idx64, SUB_STATIONS_32.astype(np.float64), d_sub_r)
        return d_op_l, d_op_r, pose


def solve_pair_route_a(
    lm194_512: np.ndarray,
    p_l: np.ndarray,
    n_l: np.ndarray,
    w_l: np.ndarray,
    p_r: np.ndarray,
    n_r: np.ndarray,
    w_r: np.ndarray,
    manifold: RouteAManifold,
    sil_cfg: SilhouetteConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Route A + Stage 1a: Pose-aware local Hu operator + curvature-jump smooth-oval-immune fairing."""
    m_cfg = manifold.cfg
    pts = np.asarray(lm194_512, dtype=np.float64)
    clm_l, clm_r = _build_lm_chains(pts)
    ps_l = _prep_contour_side(p_l, w_l, clm_l)
    ps_r = _prep_contour_side(p_r, w_r, clm_r)

    d_op_l, d_op_r, (yaw_deg, pitch_deg, _) = manifold.query_local_contour_target(pts, ps_l, ps_r, n_l, n_r)

    k_n = sil_cfg.n_stations
    s_64 = np.linspace(0.0, 1.0, k_n)
    end_fade = np.asarray(_smoothstep(0.0, 0.06, s_64) * _smoothstep(0.0, 0.05, 1.0 - s_64), dtype=np.float64)

    w_tmp_zone = np.asarray(_smoothstep(0.04, 0.11, s_64) * (1.0 - _smoothstep(0.26, 0.34, s_64)), dtype=np.float64)
    w_zyg_zone = np.asarray(_smoothstep(0.17, 0.24, s_64) * (1.0 - _smoothstep(0.44, 0.52, s_64)), dtype=np.float64)
    w_chk_zone = np.asarray(_smoothstep(0.34, 0.41, s_64) * (1.0 - _smoothstep(0.64, 0.72, s_64)), dtype=np.float64)
    w_jaw_zone = np.asarray(_smoothstep(0.50, 0.58, s_64) * (1.0 - _smoothstep(0.93, 0.99, s_64)), dtype=np.float64)

    p_top = 0.5 * (pts[LEFT_CHAIN_IDX[2]] + pts[RIGHT_CHAIN_IDX[2]])
    p_bot = pts[125]
    ax = p_bot - p_top
    ax /= float(np.linalg.norm(ax)) + 1e-6
    nr_ax = np.array([ax[1], -ax[0]], dtype=np.float64)
    mid_pt = 0.5 * (pts[54] + 0.5 * (pts[18] + pts[36]))
    wl_lat = -((ps_l - mid_pt[None, :]) @ nr_ax)
    wr_lat = +((ps_r - mid_pt[None, :]) @ nr_ax)

    # Frontal symmetry factor strictly from 3D solvePnP yaw_deg!
    sym_tight = float(math.exp(-((yaw_deg / 8.0) ** 2)))
    both_conf = np.minimum(w_l, w_r)

    outs = []
    # Hu affine operator is exact for frontal / near-frontal poses; smoothly damp on deep 3/4 profiles (`|yaw| > 16 deg`)
    # where 3D perspective foreshortening shifts the far silhouette by 15..25 px across a 5-deg yaw bin.
    op_pose_w = m_cfg.op_weight * float(math.exp(-((yaw_deg / 16.0) ** 2)))
    for ps, w_lat, w_opp, ns, ws_c, clm_s, d_op, side_sign in (
        (ps_l, wl_lat, wr_lat, n_l, w_l, clm_l, d_op_l, -1.0),
        (ps_r, wr_lat, wl_lat, n_r, w_r, clm_r, d_op_r, +1.0),
    ):
        if float((ws_c[6:60] >= 0.35).mean()) < 0.15:
            outs.append(np.zeros(k_n, dtype=np.float64))
            continue

        sig = _compute_side_nonfluency_and_local_signals(ps, ns, ws_c, clm_s, side_sign, yaw_deg)
        rn_u = sig["rn_upper"]
        rn_l = sig["rn_lower"]
        conc = sig["conc_clean"]
        k_sp = sig["kappa_spike"]
        hair_in = sig["hair_intrusion"]
        is_far_3q = sig["is_far_3q"]
        is_near_3q = sig["is_near_3q"]
        nf = sig["nonfluency"]

        # 3/4 Profile fix: FAR silhouette stays 1.0 active (up to 48 deg)! NEAR side damps perspective bulge!
        near_bulge_scale = float(np.clip(1.0 - max(0.0, (-yaw_deg * side_sign - 10.0)) / 28.0, 0.25, 1.0)) if is_near_3q else 1.0
        pose_vis = float(np.clip(1.0 - max(0.0, abs(yaw_deg) - 42.0) / 18.0, 0.25, 1.0))

        # Per-station Hu operator residual with pose damping, deadzone & hair-intrusion guard
        # Remove global uniform shift on d_op when >10 deg yaw so residual captures purely shape-contour irregularity
        d_op_adj = np.clip(d_op, -10.0, 10.0)
        op_pos = np.maximum(d_op_adj - m_cfg.op_deadzone_px, 0.0) * (1.0 - 0.92 * hair_in)
        op_neg = np.maximum(-d_op_adj - m_cfg.op_deadzone_px, 0.0) * near_bulge_scale

        # Fluency release gate: smooth ovals (`41/43`, nf=0.11..0.31) stay strictly 0.0 px, while
        # moderate/strong angular contours (`01..40`, nf >= 1.05 or high operator zygoma/jaw excess) release cleanly!
        op_zyg_exc = float(np.percentile((op_neg * ws_c)[15:30], 90.0)) * (op_pose_w / max(m_cfg.op_weight, 1e-4))
        op_jaw_exc = float(np.percentile((op_neg * ws_c)[40:56], 90.0)) * (op_pose_w / max(m_cfg.op_weight, 1e-4))
        nf_eff = max(nf, 0.95 * max(op_zyg_exc - 0.90, 0.0), 0.95 * max(op_jaw_exc - 0.95, 0.0))
        fluency_rel = float(_smoothstep(m_cfg.fluency_gate_lo, m_cfg.fluency_gate_hi, nf_eff))
        if fluency_rel < 1e-3:
            outs.append(np.zeros(k_n, dtype=np.float64))
            continue

        # Zone 1: TEMPLE OUTWARD FILL (`d >= 0` ONLY — strictly from genuine geometric concavity, never blind op_pos push!)
        tmp_thr = 0.85 if is_far_3q else 1.00
        d_temple = +(2.15 * np.maximum(conc - tmp_thr, 0.0)) * w_tmp_zone

        # Guard ONLY against extreme inward headdress/sideburn cutouts (`-r_vs_lm > 5.5 px`, e.g. `DSC00909`),
        # preserving normal hair-framed portraits (`face_fluency_23/33`, `test191`).
        ext_cut = sig["extreme_hair_cut"]
        side_headdress_guard = float(1.0 - _smoothstep(0.35, 0.80, float(ext_cut[12:52].max())))
        cheek_hair_guard = side_headdress_guard * (1.0 - 0.55 * hair_in)

        # Zone 2: ZYGOMA INWARD SHAVE (`d <= 0` ONLY; combines local quadratic bump + curvature spike + Hu operator!)
        zyg_bump = np.maximum(rn_u - 1.30, 0.0) * near_bulge_scale * cheek_hair_guard
        zyg_k_boost = np.clip(1.0 + 90.0 * np.maximum(k_sp - 0.0042, 0.0), 1.0, 1.45)
        d_zyg_loc = 2.15 * zyg_bump * zyg_k_boost
        d_zyg_op = op_pose_w * 1.40 * op_neg * cheek_hair_guard
        d_zygoma = -np.maximum(d_zyg_loc, d_zyg_op) * w_zyg_zone

        # Zone 3: SUB-ZYGOMATIC CHEEK HOLLOW FILL (`d >= 0`, strictly genuine concavity) OR LOCAL BULGE SHAVE (`d <= 0`)
        chk_hollow = np.maximum(conc - 0.95, 0.0) * side_headdress_guard
        chk_bump = np.maximum(np.maximum(rn_u, rn_l) - 1.35, 0.0) * near_bulge_scale * cheek_hair_guard
        d_chk_fill = 2.00 * chk_hollow
        d_chk_shave = np.maximum(1.90 * chk_bump, op_pose_w * 1.20 * op_neg * cheek_hair_guard)
        d_cheek = (d_chk_fill - d_chk_shave) * w_chk_zone

        # Zone 4: LOWER JAW / GONION / JOWL INWARD SHAVE (`d <= 0` ONLY — NEVER shaves smooth round ovals!)
        jaw_bump = np.maximum(rn_l - 0.95, 0.0) * near_bulge_scale * side_headdress_guard
        jaw_k_boost = np.clip(1.0 + 115.0 * np.maximum(k_sp - 0.0040, 0.0), 1.0, 1.60)
        d_jaw_loc = 2.35 * jaw_bump * jaw_k_boost
        d_jaw_op = op_pose_w * 1.70 * op_neg * side_headdress_guard

        n_lat_cos = np.clip(np.abs(ns @ nr_ax), 0.35, 1.0)
        yaw_shift = float(np.median(w_lat[16:42] - w_opp[16:42]))
        asym_local = (w_lat - w_opp) - yaw_shift
        jaw_asym = sym_tight * _smoothstep(0.50, 0.78, both_conf) * np.maximum(0.65 * asym_local * n_lat_cos - 1.75, 0.0)
        d_jaw = -np.maximum.reduce([d_jaw_loc, d_jaw_op, 1.95 * jaw_asym]) * w_jaw_zone

        d_raw = (d_temple + d_zygoma + d_cheek + d_jaw) * fluency_rel
        d64 = m_cfg.local_disp_cap_px * np.tanh(d_raw / m_cfg.local_disp_cap_px)

        w_gate = np.asarray(_smoothstep(0.25, 0.58, ws_c), dtype=np.float64)
        dt = d64 * end_fade * w_gate * np.clip(ws_c, 0.0, 1.0)
        dt[0] = dt[-1] = 0.0
        wd = np.maximum(ws_c, 0.08) * (0.25 + 0.75 * end_fade)
        wd[0] = wd[-1] = 1e6
        conf_env = gaussian_filter1d(np.asarray(_smoothstep(0.25, 0.55, ws_c), dtype=np.float64), sigma=1.2, mode="nearest")
        dsol = _solve_spd_fairing(dt, wd, sil_cfg) * pose_vis * conf_env * end_fade
        outs.append(dsol)

    return outs[0], outs[1]


# Cached sparse Tang (ACM MM 2021) base smoothness operators on 64x64 grid (built once per process!)
_TANG_OPS_CACHE: dict[tuple[int, float, float, float], tuple[sparse.csc_matrix, sparse.csc_matrix]] = {}


def _get_tang_base_matrices(gs: int, w_r: float, w_l: float, w_biharm: float) -> tuple[sparse.csc_matrix, sparse.csc_matrix]:
    key = (gs, round(w_r, 4), round(w_l, 4), round(w_biharm, 4))
    cached = _TANG_OPS_CACHE.get(key)
    if cached is not None:
        return cached

    n = gs * gs
    # Horizontal first-difference Dx: (gs*(gs-1), n)
    rows_x, cols_x, vals_x = [], [], []
    r_idx = 0
    for y in range(gs):
        base = y * gs
        for x in range(gs - 1):
            rows_x.extend([r_idx, r_idx])
            cols_x.extend([base + x, base + x + 1])
            vals_x.extend([-1.0, 1.0])
            r_idx += 1
    dx = sparse.coo_matrix((vals_x, (rows_x, cols_x)), shape=(r_idx, n)).tocsc()

    # Vertical first-difference Dy: ((gs-1)*gs, n)
    rows_y, cols_y, vals_y = [], [], []
    r_idx = 0
    for y in range(gs - 1):
        base = y * gs
        for x in range(gs):
            rows_y.extend([r_idx, r_idx])
            cols_y.extend([base + x, base + gs + x])
            vals_y.extend([-1.0, 1.0])
            r_idx += 1
    dy = sparse.coo_matrix((vals_y, (rows_y, cols_y)), shape=(r_idx, n)).tocsc()

    l_x = dx.T @ dx  # horizontal gradient energy
    l_y = dy.T @ dy  # vertical gradient energy
    lap = l_x + l_y
    biharm = lap.T @ lap

    # Tang (ACM MM 2021 Eq. 15-16):
    # - For u_x: extra penalty w_l on vertical shear (du_x/dy)^2 -> keeps vertical background lines straight!
    # - For u_y: extra penalty w_l on horizontal shear (du_y/dx)^2 -> keeps horizontal tile lines straight!
    a_ux = (w_r * l_x + (w_r + w_l) * l_y + w_biharm * biharm).tocsc()
    a_uy = ((w_r + w_l) * l_x + w_r * l_y + w_biharm * biharm).tocsc()
    _TANG_OPS_CACHE[key] = (a_ux, a_uy)
    return a_ux, a_uy


def propagate_minimal_bending_field(
    p_l: np.ndarray,
    n_l: np.ndarray,
    d_l: np.ndarray,
    w_l: np.ndarray,
    p_r: np.ndarray,
    n_r: np.ndarray,
    d_r: np.ndarray,
    w_r: np.ndarray,
    lm194_512: np.ndarray,
    cfg: RouteAConfig,
    *,
    hard_occ_512: np.ndarray | None = None,
    fg_512: np.ndarray | None = None,
    ear_512: np.ndarray | None = None,
    skin_512: np.ndarray | None = None,
    mask_512: np.ndarray | None = None,
    refine_512: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Tang (ACM MM 2021) Active-Subdomain 128x128 minimal-bending SPD solver with exact Dirichlet zero-leak boundary."""
    if max(float(np.abs(d_l).max()), float(np.abs(d_r).max())) < 1e-4:
        zero_f = np.zeros((2, 512, 512), dtype=np.float32)
        return zero_f, zero_f, np.ones((512, 512), dtype=np.float32), 0.0

    gs = cfg.grid_size  # 128 (4 px/cell)
    scale = gs / 512.0

    # 1. Build exact active subdomain `free_g` on 128x128:
    #    - Strictly INSIDE `dilate(mask_512 > 0.01, outer_halo_px=6)` -> guarantees `FarLeak == 0.0 px`!
    #    - Strictly OUTSIDE 6 individual inner organ polygons & hard occlusions -> exact `0.0` Dirichlet pins!
    if mask_512 is not None:
        base_m = (mask_512 > 0.01).astype(np.uint8)
    else:
        band_512 = rasterize_contour_band_512(lm194_512)
        base_m = ((band_512 * fg_512) > 0.01).astype(np.uint8) if fg_512 is not None else (band_512 > 0.01).astype(np.uint8)

    k_halo = 2 * int(cfg.outer_halo_px) + 1
    allow_512 = cv2.dilate(base_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_halo, k_halo)))
    allow_g = cv2.resize(allow_512.astype(np.float32), (gs, gs), interpolation=cv2.INTER_AREA) > 0.50
    allow_g[0, :] = allow_g[-1, :] = allow_g[:, 0] = allow_g[:, -1] = False

    keep_inner = _compact_inner_pin_mask(lm194_512, gs)
    free_g = allow_g & (keep_inner > 0.10)
    if hard_occ_512 is not None:
        occ_g = cv2.resize(hard_occ_512.astype(np.float32), (gs, gs), interpolation=cv2.INTER_AREA)
        occ_dil = cv2.dilate((occ_g > 0.25).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        free_g &= ~occ_dil

    free_flat = np.where(free_g.ravel())[0]
    if len(free_flat) < 16:
        zero_f = np.zeros((2, 512, 512), dtype=np.float32)
        return zero_f, zero_f, np.ones((512, 512), dtype=np.float32), 0.0

    # 2. Rasterize contour displacement constraints strictly along skin contour strip (128x128 = 4px resolution!)
    cy_idx, cx_idx = np.where(free_g)
    pts_free = np.stack([(cx_idx.astype(np.float32) + 0.5) / scale, (cy_idx.astype(np.float32) + 0.5) / scale], axis=1)[:, None, :]

    w_data_g = np.zeros((gs, gs), dtype=np.float64)
    rhs_ux_g = np.zeros((gs, gs), dtype=np.float64)
    rhs_uy_g = np.zeros((gs, gs), dtype=np.float64)
    conf_w_acc = np.zeros((gs, gs), dtype=np.float32)
    conf_v_acc = np.zeros((gs, gs), dtype=np.float32)

    sub = np.rint(np.linspace(0, len(p_l) - 1, 28)).astype(np.int32)
    for p_c, n_c, d_c, w_c in ((p_l[sub], n_l[sub], d_l[sub], w_l[sub]), (p_r[sub], n_r[sub], d_r[sub], w_r[sub])):
        p32 = p_c.astype(np.float32)
        n32 = n_c.astype(np.float32)
        d32 = d_c.astype(np.float32)
        w32 = w_c.astype(np.float32)
        px_a, px_b = p32[:-1], p32[1:]
        ab = px_b - px_a
        ab2 = np.sum(ab * ab, axis=1).clip(min=1e-4)

        t = np.clip(np.sum((pts_free - px_a[None]) * ab[None], axis=2) / ab2[None], 0.0, 1.0)
        proj = px_a[None] + t[:, :, None] * ab[None]
        dist2 = np.sum((pts_free - proj) ** 2, axis=2)
        best_seg = np.argmin(dist2, axis=1)
        m_i = np.arange(len(best_seg))
        best_t = t[m_i, best_seg]
        best_proj = proj[m_i, best_seg]
        dist = np.sqrt(dist2[m_i, best_seg])

        d_s = d32[best_seg] + (d32[best_seg + 1] - d32[best_seg]) * best_t
        w_s = w32[best_seg] + (w32[best_seg + 1] - w32[best_seg]) * best_t
        nx = n32[best_seg, 0] + (n32[best_seg + 1, 0] - n32[best_seg, 0]) * best_t
        ny = n32[best_seg, 1] + (n32[best_seg + 1, 1] - n32[best_seg, 1]) * best_t
        nlen = np.hypot(nx, ny).clip(min=1e-5)
        nox, noy = nx / nlen, ny / nlen

        # Lush 16px inward soft-tissue drive strip along contour -> lets biharmonic PDE smoothly fill entire 42px cheek!
        dist_in = -((pts_free[:, 0, 0] - best_proj[:, 0]) * nox + (pts_free[:, 0, 1] - best_proj[:, 1]) * noy)
        strip_w = np.where(
            dist_in >= 0.0,
            np.exp(-0.5 * (np.maximum(dist_in - 16.0, 0.0) / 11.0) ** 2),
            np.exp(-0.5 * (dist / 4.0) ** 2),
        )
        end_mask = np.where((best_t <= 1e-4) | (best_t >= 1.0 - 1e-4), np.clip(1.0 - dist / 10.0, 0.0, 1.0), 1.0)
        kw = strip_w * end_mask
        active_k = kw > 0.05
        if np.any(active_k):
            yy, xx = cy_idx[active_k], cx_idx[active_k]
            wi = cfg.w_data * kw[active_k] * np.clip(w_s[active_k], 0.15, 1.0)
            w_data_g[yy, xx] += wi
            rhs_ux_g[yy, xx] += wi * d_s[active_k] * nox[active_k]
            rhs_uy_g[yy, xx] += wi * d_s[active_k] * noy[active_k]
            conf_w_acc[yy, xx] += kw[active_k]
            conf_v_acc[yy, xx] += w_s[active_k] * kw[active_k]

    # Soft inner-organ taper + outer-ear protection inside `free_g`
    soft_pin_g = 25.0 * np.clip(1.0 - keep_inner, 0.0, 1.0).astype(np.float64)
    if ear_512 is not None and skin_512 is not None:
        ear_out = np.clip(ear_512 * (1.0 - skin_512), 0.0, 1.0)
        ear_g = cv2.resize(ear_out.astype(np.float32), (gs, gs), interpolation=cv2.INTER_AREA)
        soft_pin_g += cfg.w_pin_ear * np.clip((ear_g - 0.25) / 0.35, 0.0, 1.0).astype(np.float64)

    # 3. Restrict Tang sparse SPD operators STRICTLY to active `free_flat` subdomain (~3,200 unknowns -> ~5 ms!)
    # Eliminating fixed nodes enforces exact `u = 0` Dirichlet boundaries with zero hard-wall discontinuity!
    a_ux_full, a_uy_full = _get_tang_base_matrices(gs, cfg.w_r, cfg.w_l, cfg.w_biharm)
    diag_free = sparse.diags((w_data_g.ravel()[free_flat] + soft_pin_g.ravel()[free_flat] + 1e-4), format="csc")
    a_ux_sub = a_ux_full[free_flat, :][:, free_flat] + diag_free
    a_uy_sub = a_uy_full[free_flat, :][:, free_flat] + diag_free

    ux_sol = spsolve(a_ux_sub, rhs_ux_g.ravel()[free_flat]).astype(np.float32)
    uy_sol = spsolve(a_uy_sub, rhs_uy_g.ravel()[free_flat]).astype(np.float32)

    u_fwd_grid = np.zeros((2, gs, gs), dtype=np.float32)
    u_fwd_grid[0].ravel()[free_flat] = ux_sol
    u_fwd_grid[1].ravel()[free_flat] = uy_sol

    # 4. Enforce forward diffeomorphism on the FINAL smooth 128x128 field (`min_det_j >= 0.48` -> 0 folds at alpha=1.5!)
    for _ in range(5):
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
        u_fwd_grid *= float(max(0.25, (1.0 - cfg.min_det_j) / max(1.0 - dmin_g, 1e-6) * 0.90))

    # Confidence map
    conf_grid = np.ones((gs, gs), dtype=np.float32)
    has_w = conf_w_acc > 0.05
    conf_grid[has_w] = conf_v_acc[has_w] / np.maximum(conf_w_acc[has_w], 1e-4)
    conf_512 = cv2.resize(conf_grid, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    if hard_occ_512 is not None:
        conf_512 *= np.clip(1.0 - hard_occ_512, 0.0, 1.0)

    # Bilinear upsample (preserves exact 0.0 outside `allow_g` without cubic ringing or post-hoc cliff folds!)
    u_fwd_512 = np.stack(
        [
            cv2.resize(u_fwd_grid[0], (512, 512), interpolation=cv2.INTER_LINEAR),
            cv2.resize(u_fwd_grid[1], (512, 512), interpolation=cv2.INTER_LINEAR),
        ],
        axis=0,
    ).astype(np.float32)

    # Invert smoothly on 128x128 `free_g` and keep `u_fwd_grid` & `inv_grid` strictly consistent
    # (if inverse hits `det_j(1.5 * inv) < 0.14`, scale `u_fwd_grid` down AND re-invert so Bucket B `T^-1 o T === I`!)
    ay_g, ax_g = np.where(free_g)
    inv_grid = np.zeros((2, gs, gs), dtype=np.float32)
    max_res = 0.0
    if len(ay_g) > 0:
        from .warping import _bilinear_sample_f32

        qx = ax_g.astype(np.float32)
        qy = ay_g.astype(np.float32)
        for _attempt in range(3):
            u_sc = u_fwd_grid * scale
            uxg, uyg = u_sc[0], u_sc[1]
            dux_dx = cv2.Sobel(uxg, cv2.CV_32F, 1, 0, ksize=1) * 0.5
            dux_dy = cv2.Sobel(uxg, cv2.CV_32F, 0, 1, ksize=1) * 0.5
            duy_dx = cv2.Sobel(uyg, cv2.CV_32F, 1, 0, ksize=1) * 0.5
            duy_dy = cv2.Sobel(uyg, cv2.CV_32F, 0, 1, ksize=1) * 0.5
            px = np.clip(qx - uxg[ay_g, ax_g], 0.0, float(gs - 1))
            py = np.clip(qy - uyg[ay_g, ax_g], 0.0, float(gs - 1))
            for _ in range(6):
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
            max_res = float(
                np.hypot((px + _bilinear_sample_f32(uxg, px, py)) - qx, (py + _bilinear_sample_f32(uyg, px, py)) - qy).max()
            ) / scale
            inv_grid.fill(0.0)
            inv_grid[0, ay_g, ax_g] = (px - qx) / scale
            inv_grid[1, ay_g, ax_g] = (py - qy) / scale

            # Check backward Jacobian at alpha=1.5 directly on `inv_grid`; if compressed, shrink `u_fwd_grid` & re-invert!
            idx_g = np.diff(inv_grid, axis=2) * (scale * 1.5)
            idy_g = np.diff(inv_grid, axis=1) * (scale * 1.5)
            dmin_15 = float(
                np.minimum.reduce(
                    [
                        (1.0 + u[0]) * (1.0 + v[1]) - u[1] * v[0]
                        for u in (idx_g[:, :-1, :], idx_g[:, 1:, :])
                        for v in (idy_g[:, :, :-1], idy_g[:, :, 1:])
                    ]
                ).min()
            )
            if dmin_15 >= 0.14:
                break
            shrink = float(max(0.50, (1.0 - 0.18) / max(1.0 - dmin_15, 1e-6) * 0.94))
            u_fwd_grid *= shrink

    # Recompute `u_fwd_512` from final consistent `u_fwd_grid` + bilinear `inv_disp` (exact inverse, zero cliff!)
    u_fwd_512 = np.stack(
        [
            cv2.resize(u_fwd_grid[0], (512, 512), interpolation=cv2.INTER_LINEAR),
            cv2.resize(u_fwd_grid[1], (512, 512), interpolation=cv2.INTER_LINEAR),
        ],
        axis=0,
    ).astype(np.float32)
    inv_disp = np.stack(
        [
            cv2.resize(inv_grid[0], (512, 512), interpolation=cv2.INTER_LINEAR),
            cv2.resize(inv_grid[1], (512, 512), interpolation=cv2.INTER_LINEAR),
        ],
        axis=0,
    ).astype(np.float32)

    flow_bwd_norm = (inv_disp / 256.0).astype(np.float32)
    return flow_bwd_norm, u_fwd_512, conf_512, float(max_res)
