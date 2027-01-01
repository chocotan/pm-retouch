"""Loss functions for teacher-free optical-flow face fluency training."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def charbonnier(diff: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    return torch.sqrt(diff * diff + eps * eps) - eps


def jacobian_det_512(flow_px512: torch.Tensor) -> torch.Tensor:
    """Compute bilinear cell corner Jacobian determinant in px512 units (`[B, 4, 511, 511]`)."""
    dx = flow_px512.diff(dim=3)
    dy = flow_px512.diff(dim=2)
    corners = []
    for u in (dx[:, :, :-1, :], dx[:, :, 1:, :]):
        for v in (dy[:, :, :, :-1], dy[:, :, :, 1:]):
            corners.append((1.0 + u[:, 0]) * (1.0 + v[:, 1]) - u[:, 1] * v[:, 0])
    return torch.stack(corners, dim=1)


def far_outside_mask_512(mask_b1hw: torch.Tensor, radius: int = 8) -> torch.Tensor:
    near = F.max_pool2d((mask_b1hw > 0.01).float(), kernel_size=2 * radius + 1, stride=1, padding=radius)
    return near <= 0.0


def warp_image_half_canvas(img_m11: torch.Tensor, flow_norm: torch.Tensor) -> torch.Tensor:
    """Differentiable PyTorch grid_sample matching `backward_warp_half_canvas` (`dst(x) = src(x + 256*f)`)."""
    b, _, h, w = img_m11.shape
    ys, xs = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=img_m11.device, dtype=img_m11.dtype),
        torch.linspace(-1.0, 1.0, w, device=img_m11.device, dtype=img_m11.dtype),
        indexing="ij",
    )
    base = torch.stack([xs, ys], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
    # Note: in align_corners=True normalized grid [-1, 1], step of 256 px at W=512 equals 256 * (2 / (W-1))
    # Use exact pixel-to-norm factor W / (W - 1) so 1.0 half-canvas == 0.5 * W pixels
    scale_x = float(w) / float(max(w - 1, 1))
    scale_y = float(h) / float(max(h - 1, 1))
    disp_grid = torch.stack([flow_norm[:, 0] * scale_x, flow_norm[:, 1] * scale_y], dim=-1)
    grid = (base + disp_grid).clamp(-1.0, 1.0)
    return F.grid_sample(img_m11, grid, mode="bilinear", padding_mode="border", align_corners=True)


def compute_fluency_loss(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    mask_b1hw: torch.Tensor,
    *,
    is_smooth_neg: torch.Tensor | None = None,
    input_rgb_m11: torch.Tensor | None = None,
    clean_rgb_m11: torch.Tensor | None = None,
    has_clean_rgb: torch.Tensor | None = None,
    neg_weight: float = 0.8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Multi-scale geometric flow loss in px512 units + Jacobian + smoothness + self-warp check."""
    d = pred_norm.float() * 256.0
    t = target_norm.float() * 256.0

    diff = d - t
    epe = torch.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2 + 1e-6)
    pred_mag = torch.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + 1e-6)
    tgt_mag = torch.sqrt(t[:, 0] ** 2 + t[:, 1] ** 2 + 1e-6)

    band = (mask_b1hw[:, 0] > 0.05).float()
    far_out = far_outside_mask_512(mask_b1hw, radius=24)[:, 0].float()

    # 1. Decoupled active vs quiet vs far EPE (eliminates 50x background pixel dilution)
    strong = (tgt_mag >= 1.5).float()
    weak = ((tgt_mag >= 0.25) & (tgt_mag < 1.5)).float()
    quiet_band = band * (tgt_mag < 0.25).float()
    w_act = 1.0 * weak + 2.0 * strong
    charb = charbonnier(epe, eps=0.05)
    loss_epe_act = (charb * w_act).sum() / w_act.sum().clamp(min=1.0)
    loss_epe_quiet = (charb * quiet_band).sum() / quiet_band.sum().clamp(min=1.0)
    loss_epe_far = (charb * far_out).sum() / far_out.sum().clamp(min=1.0)
    loss_epe = 2.5 * loss_epe_act + 0.6 * loss_epe_quiet + 0.5 * loss_epe_far

    # 2. Active directional cosine (oracle=0 at tgt_mag>=0.35, bounded gradient at zero-init)
    act = (tgt_mag >= 0.35).float()
    act_w = act * (tgt_mag / (tgt_mag + 0.40))
    act_sum = act_w.sum().clamp(min=1.0)
    cos = (d[:, 0] * t[:, 0] + d[:, 1] * t[:, 1]) / (pred_mag.clamp(min=0.35) * tgt_mag + 1e-6)
    loss_cos = ((1.0 - cos) * act_w).sum() / act_sum
    loss_mag = (F.smooth_l1_loss(pred_mag, tgt_mag, reduction="none", beta=0.5) * act).sum() / act.sum().clamp(min=1.0)

    # 3. Spatial gradient + Laplacian smoothness
    grad_x = (d.diff(dim=3) - t.diff(dim=3)).abs().mean()
    grad_y = (d.diff(dim=2) - t.diff(dim=2)).abs().mean()
    loss_grad = 0.5 * (grad_x + grad_y)
    lap_x = d[:, :, :, 2:] - 2.0 * d[:, :, :, 1:-1] + d[:, :, :, :-2]
    lap_y = d[:, :, 2:, :] - 2.0 * d[:, :, 1:-1, :] + d[:, :, :-2, :]
    loss_lap = 0.5 * (lap_x.abs().mean() + lap_y.abs().mean())

    # 4. Jacobian fold-prevention hinge
    det_j = jacobian_det_512(d)
    loss_jac = F.relu(0.45 - det_j).pow(2).mean()

    # 5. Zero-perturbation smooth-face deadzone hinge (preserves subtle 0.5-3px real-face recall)
    if is_smooth_neg is not None and is_smooth_neg.any():
        neg_m = is_smooth_neg.float().view(-1, 1, 1) * band
        neg_den = neg_m.sum().clamp(min=1.0)
        loss_neg = ((0.15 * pred_mag + 1.5 * F.relu(pred_mag - 0.20)) * neg_m).sum() / neg_den
    else:
        loss_neg = pred_norm.new_tensor(0.0)

    # 6. Auxiliary self-supervised photometric warp consistency (only when clean RGB is provided)
    if input_rgb_m11 is not None and clean_rgb_m11 is not None and has_clean_rgb is not None and has_clean_rgb.any():
        warped = warp_image_half_canvas(input_rgb_m11, pred_norm)
        ph_w = has_clean_rgb.float().view(-1, 1, 1, 1) * mask_b1hw
        ph_den = (ph_w.sum() * 3.0).clamp(min=1.0)
        loss_photo = (charbonnier(warped - clean_rgb_m11, eps=0.01) * ph_w).sum() / ph_den
    else:
        loss_photo = pred_norm.new_tensor(0.0)

    total = (
        1.0 * loss_epe
        + 1.5 * loss_cos
        + 1.0 * loss_mag
        + 1.0 * loss_grad
        + 0.10 * loss_lap
        + 8.0 * loss_jac
        + float(neg_weight) * loss_neg
        + 0.5 * loss_photo
    )
    parts = {
        "epe": loss_epe.detach(),
        "cos": loss_cos.detach(),
        "mag": loss_mag.detach(),
        "grad": loss_grad.detach(),
        "lap": loss_lap.detach(),
        "jac": loss_jac.detach(),
        "neg": loss_neg.detach(),
        "photo": loss_photo.detach(),
    }
    return total, parts


def compute_fluency_loss_v3(
    pred_norm: torch.Tensor,
    target_norm: torch.Tensor,
    mask_b1hw: torch.Tensor,
    conf_b1hw: torch.Tensor,
    *,
    is_smooth_neg: torch.Tensor | None = None,
    neg_weight: float = 1.1,
    far_radius: int = 24,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """V3.5/V5 confidence-weighted multi-scale flow loss (Oracle === 0.0, weak-positive amplitude lock)."""
    d = pred_norm.float() * 256.0
    t = target_norm.float() * 256.0
    conf = conf_b1hw[:, 0].float().clamp(0.0, 1.0)

    diff = d - t
    pred_mag = torch.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2 + 1e-6)
    pred_mag_zero = pred_mag - 1e-3  # Exact 0.0 at d == 0 for Oracle === 0.0
    tgt_mag = torch.sqrt(t[:, 0] ** 2 + t[:, 1] ** 2 + 1e-6)

    far_out = far_outside_mask_512(mask_b1hw, radius=far_radius)[:, 0].float()

    # 1. Confidence-weighted decoupled active vs quiet-near vs far EPE (unbiased active EPE + crisp quiet suppression)
    strong = (tgt_mag >= 1.80).float()
    weak = ((tgt_mag >= 0.25) & (tgt_mag < 1.80)).float()
    quiet_near = (1.0 - far_out) * (tgt_mag < 0.25).float()
    w_act = (1.6 * weak + 2.0 * strong) * conf
    charb = torch.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2 + 0.05 ** 2) - 0.05
    loss_epe_act = (charb * w_act).sum() / w_act.sum().clamp(min=1.0)
    loss_epe_quiet = (charb * quiet_near * conf).sum() / (quiet_near * conf).sum().clamp(min=1.0)
    loss_epe_far = (charb * far_out).sum() / far_out.sum().clamp(min=1.0)
    loss_epe = 2.5 * loss_epe_act + 0.90 * loss_epe_quiet + 0.5 * loss_epe_far

    # 2. Confidence-weighted active directional cosine, strong-only 1.20 under-weight & RMS amplitude lock (Oracle === 0.0)
    act = (tgt_mag >= 0.35).float()
    act_w = act * conf * (tgt_mag / (tgt_mag + 0.40))
    act_sum = act_w.sum().clamp(min=1.0)
    cos = (d[:, 0] * t[:, 0] + d[:, 1] * t[:, 1]) / (pred_mag.clamp(min=0.35) * tgt_mag + 1e-6)
    loss_cos = ((1.0 - cos) * act_w).sum() / act_sum
    under_w = torch.where((tgt_mag >= 1.50) & (pred_mag < tgt_mag), 1.20, 1.0)
    mag_w = act * conf * under_w
    loss_mag = (F.smooth_l1_loss(pred_mag, tgt_mag, reduction="none", beta=0.45) * mag_w).sum() / mag_w.sum().clamp(min=1.0)

    # Per-sample active RMS amplitude lock strictly on strong defects (tgt_mag >= 1.20) so weak/smooth contours never over-inflate
    amp_mask = ((tgt_mag >= 1.20) & (conf >= 0.40)).float() * conf
    amp_cnt = amp_mask.sum(dim=(1, 2))
    valid_amp = amp_cnt >= 24.0
    if valid_amp.any():
        p_sq = ((d[:, 0] ** 2 + d[:, 1] ** 2) * amp_mask).sum(dim=(1, 2)) / amp_cnt.clamp(min=1.0)
        t_sq = ((t[:, 0] ** 2 + t[:, 1] ** 2) * amp_mask).sum(dim=(1, 2)) / amp_cnt.clamp(min=1.0)
        p_rms = torch.sqrt(p_sq + 1e-6)
        t_rms = torch.sqrt(t_sq + 1e-6)
        amp_under = torch.where(p_rms < t_rms, 1.15, 1.0)
        amp_err = F.smooth_l1_loss(p_rms, t_rms, reduction="none", beta=0.35) * amp_under
        loss_amp = amp_err[valid_amp].mean()
    else:
        loss_amp = pred_norm.new_tensor(0.0)

    # 3. Band-matched multi-scale flow gradient loss (strides 1, 4, 12 over union support mask)
    m_pos = (mask_b1hw[:, 0] > 0.02).float()
    loss_ms_grad = pred_norm.new_tensor(0.0)
    for stride, sw in ((1, 0.50), (4, 0.30), (12, 0.20)):
        u_x = ((m_pos[:, :, stride:] > 0.5) | (m_pos[:, :, :-stride] > 0.5)).float()
        c_x = torch.minimum(conf[:, :, stride:], conf[:, :, :-stride]) * u_x
        gx_err = (diff[:, :, :, stride:] - diff[:, :, :, :-stride]).abs().sum(dim=1)
        u_y = ((m_pos[:, stride:, :] > 0.5) | (m_pos[:, :-stride, :] > 0.5)).float()
        c_y = torch.minimum(conf[:, stride:, :], conf[:, :-stride, :]) * u_y
        gy_err = (diff[:, :, stride:, :] - diff[:, :, :-stride, :]).abs().sum(dim=1)
        loss_ms_grad = loss_ms_grad + sw * (
            (gx_err * c_x).sum() / c_x.sum().clamp(min=1.0)
            + (gy_err * c_y).sum() / c_y.sum().clamp(min=1.0)
        ) * 0.5

    # 4. Residual Laplacian smoothness & aligned Jacobian fold-prevention hinge (Oracle === 0.0)
    lap_x = diff[:, :, :, 2:] - 2.0 * diff[:, :, :, 1:-1] + diff[:, :, :, :-2]
    lap_y = diff[:, :, 2:, :] - 2.0 * diff[:, :, 1:-1, :] + diff[:, :, :-2, :]
    loss_lap = 0.5 * (lap_x.abs().mean() + lap_y.abs().mean())

    det_j = jacobian_det_512(d)
    tgt_det_j = jacobian_det_512(t).detach()
    jac_thr = torch.minimum(torch.full_like(det_j, 0.45), tgt_det_j - 1e-3)
    loss_jac = F.relu(jac_thr - det_j).pow(2).mean()

    # 5. Zero-perturbation smooth-face two-zone deadzone hinge (exact 0.0 at d == 0)
    if is_smooth_neg is not None and is_smooth_neg.any():
        neg_b = is_smooth_neg.float().view(-1, 1, 1)
        neg_band = neg_b * (mask_b1hw[:, 0] > 0.03).float()
        neg_halo = neg_b * (1.0 - far_out) * (mask_b1hw[:, 0] <= 0.03).float()
        loss_neg_band = ((0.12 * pred_mag_zero + 3.0 * F.relu(pred_mag_zero - 0.15)) * neg_band).sum() / neg_band.sum().clamp(min=1.0)
        loss_neg_halo = ((0.08 * pred_mag_zero + 1.8 * F.relu(pred_mag_zero - 0.15)) * neg_halo).sum() / neg_halo.sum().clamp(min=1.0)
        loss_neg = loss_neg_band + 0.5 * loss_neg_halo
    else:
        loss_neg = pred_norm.new_tensor(0.0)

    total = (
        1.0 * loss_epe
        + 1.5 * loss_cos
        + 1.0 * loss_mag
        + 0.55 * loss_amp
        + 0.8 * loss_ms_grad
        + 0.10 * loss_lap
        + 8.0 * loss_jac
        + float(neg_weight) * loss_neg
    )
    parts = {
        "epe": loss_epe.detach(),
        "cos": loss_cos.detach(),
        "mag": loss_mag.detach(),
        "amp": loss_amp.detach(),
        "grad": loss_ms_grad.detach(),
        "lap": loss_lap.detach(),
        "jac": loss_jac.detach(),
        "neg": loss_neg.detach(),
    }
    return total, parts
