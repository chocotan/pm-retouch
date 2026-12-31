#!/usr/bin/env python3
"""Pure-Lightroom multi-term losses for `SpatialColorMatchNet/v5` (preset disentanglement + anti-halo)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .arch import render_lut_only, srgb_to_oklab_torch

SKIN_RGB_01 = (
    (86.0 / 255.0, 58.0 / 255.0, 46.0 / 255.0),
    (142.0 / 255.0, 102.0 / 255.0, 82.0 / 255.0),
    (184.0 / 255.0, 144.0 / 255.0, 118.0 / 255.0),
    (206.0 / 255.0, 170.0 / 255.0, 148.0 / 255.0),
    (234.0 / 255.0, 210.0 / 255.0, 196.0 / 255.0),
)


class SpatialColorMatchLoss(nn.Module):
    """Balanced Pure-Lightroom loss: Oklab/RGB + amplitude lock + foliage/sky/skin + anti-halo + preset disentangle."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("oklab_w", torch.tensor([1.0, 2.5, 2.5], dtype=torch.float32).view(1, 3, 1, 1))

    @staticmethod
    def _grad_xy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dx = x[:, :, :, 1:] - x[:, :, :, :-1]
        dy = x[:, :, 1:, :] - x[:, :, :-1, :]
        return dx, dy

    @staticmethod
    def _lut_tv(delta_lut: torch.Tensor) -> torch.Tensor:
        db = (delta_lut[:, 1:] - delta_lut[:, :-1]).abs().mean()
        dg = (delta_lut[:, :, 1:] - delta_lut[:, :, :-1]).abs().mean()
        dr = (delta_lut[:, :, :, 1:] - delta_lut[:, :, :, :-1]).abs().mean()
        return (db + dg + dr) / 3.0

    @staticmethod
    def _grid_smooth_terms(grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dd_g = grid[:, 1:, :, :, :] - grid[:, :-1, :, :, :]
        dy_g = grid[:, :, 1:, :, :] - grid[:, :, :-1, :, :]
        dx_g = grid[:, :, :, 1:, :] - grid[:, :, :, :-1, :]
        l_grid_sp_tv = 0.5 * (dy_g.abs().mean() + dx_g.abs().mean())
        l_grid_sp_l2 = 0.5 * (dy_g.square().mean() + dx_g.square().mean())
        l_grid_luma_tv = dd_g.abs().mean()
        l_grid_sp_var = (grid - grid.mean(dim=(2, 3), keepdim=True)).square().mean()
        return l_grid_sp_tv, l_grid_sp_l2, l_grid_luma_tv, l_grid_sp_var

    def forward(
        self,
        *,
        out: dict[str, torch.Tensor],
        pred_rgb: torch.Tensor,
        source_rgb: torch.Tensor,
        target_rgb: torch.Tensor,
        skin_mask: torch.Tensor,
        sem4_src: torch.Tensor,
        sem4_ref: torch.Tensor,
        is_identity: torch.Tensor | None = None,
        same_preset_pair: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        ok_w = self.oklab_w.to(device=pred_rgb.device)
        pred_ok = srgb_to_oklab_torch(pred_rgb)
        tgt_ok = srgb_to_oklab_torch(target_rgb)

        # 1. Primary perceptual Oklab + sRGB L1 reconstruction
        l_oklab = ((pred_ok - tgt_ok).abs() * ok_w).mean()
        l_rgb = F.l1_loss(pred_rgb, target_rgb)

        # 2. Portrait skin fidelity emphasis
        skin_sum = skin_mask.sum().clamp_min(1.0)
        l_skin = (((pred_ok - tgt_ok).abs() * ok_w) * skin_mask).sum() / (skin_sum * 3.0)

        # 3. Active-pixel amplitude ratio lock
        act = ((target_rgb - source_rgb).abs().amax(dim=1, keepdim=True) >= (3.0 / 255.0)).float()
        act_sum = act.sum(dim=(1, 2, 3))
        if is_identity is not None:
            active_m = ((is_identity == 0) & (act_sum >= 64.0)).float()
        else:
            active_m = (act_sum >= 64.0).float()
        if active_m.sum() > 0:
            d_pred_act = ((pred_rgb - source_rgb).abs() * act).sum(dim=(1, 2, 3)) / (act_sum * 3.0).clamp_min(1.0)
            d_tgt_act = ((target_rgb - source_rgb).abs() * act).sum(dim=(1, 2, 3)) / (act_sum * 3.0).clamp_min(1.0)
            ratio = d_pred_act / d_tgt_act.clamp_min(0.004)
            l_amp = (F.smooth_l1_loss(ratio, torch.ones_like(ratio), reduction="none") * active_m).sum() / active_m.sum().clamp_min(1.0)
        else:
            l_amp = torch.zeros((), device=pred_rgb.device)

        # 4. Chromatic hue-direction cosine loss
        p_a, p_b = pred_ok[:, 1:2], pred_ok[:, 2:3]
        t_a, t_b = tgt_ok[:, 1:2], tgt_ok[:, 2:3]
        c_p = torch.sqrt(p_a * p_a + p_b * p_b + 1e-6)
        c_t = torch.sqrt(t_a * t_a + t_b * t_b + 1e-6)
        w_chr = ((c_t - 0.015) / 0.045).clamp(0.0, 1.0)
        cos_ab = (p_a * t_a + p_b * t_b) / (c_p * c_t)
        l_hue = (w_chr * (1.0 - cos_ab)).sum() / w_chr.sum().clamp_min(1.0)

        # 5. Symmetric signed skin anti-bleach & anti-darkening bias loss
        sk_den = skin_mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
        has_sk = (skin_mask.sum(dim=(1, 2, 3)) >= 64.0).float()
        if has_sk.sum() > 0:
            dL_sk = ((pred_ok[:, 0:1] - tgt_ok[:, 0:1]) * skin_mask).sum(dim=(1, 2, 3)) / sk_den
            da_sk = ((p_a - t_a) * skin_mask).sum(dim=(1, 2, 3)) / sk_den
            db_sk = ((p_b - t_b) * skin_mask).sum(dim=(1, 2, 3)) / sk_den
            dC_sk = ((c_p - c_t) * skin_mask).sum(dim=(1, 2, 3)) / sk_den
            bleach_pen = (
                1.5 * F.relu(dL_sk - 0.012)
                + 1.5 * F.relu(-dL_sk - 0.012)
                + 2.5 * F.relu(-da_sk - 0.004)
                + 2.0 * F.relu(-dC_sk - 0.006)
            )
            sk_term = dL_sk.abs() + 3.0 * da_sk.abs() + 2.5 * db_sk.abs() + bleach_pen
            l_skin_bias = (sk_term * has_sk).sum() / has_sk.sum().clamp_min(1.0)
        else:
            l_skin_bias = torch.zeros((), device=pred_rgb.device)

        # 6. Direct 3D LUT supervision + anti-halo bilateral grid restraint
        pred_lut = render_lut_only(source_rgb, out["delta_lut"])
        pred_lut_ok = srgb_to_oklab_torch(pred_lut)
        l_lut_ok = ((pred_lut_ok - tgt_ok).abs() * ok_w).mean()
        pl_a, pl_b = pred_lut_ok[:, 1:2], pred_lut_ok[:, 2:3]
        cl_p = torch.sqrt(pl_a * pl_a + pl_b * pl_b + 1e-6)
        cos_lut_ab = (pl_a * t_a + pl_b * t_b) / (cl_p * c_t)
        l_lut_hue = (w_chr * (1.0 - cos_lut_ab)).sum() / w_chr.sum().clamp_min(1.0)
        l_lut_aux = l_lut_ok + 0.8 * l_lut_hue
        l_grid_e = out["bilateral_grid"].square().mean()

        # 7. Natural Oklab foliage green-preserve & cyan-blue sky fidelity
        src_ok = srgb_to_oklab_torch(source_rgb)
        s_a, s_b = src_ok[:, 1:2], src_ok[:, 2:3]
        m_foliage = ((s_a < -0.025) & (s_b > 0.020) & (t_a < -0.008)).float()
        if m_foliage.sum() >= 64.0:
            f_den = m_foliage.sum().clamp_min(1.0)
            l_fol_p = ((p_a - t_a).abs() * 2.5 + (p_b - t_b).abs() * 1.5 + 3.0 * F.relu(p_a - t_a - 0.010) + 1.5 * (1.0 - cos_ab)) * m_foliage
            l_fol_l = ((pl_a - t_a).abs() * 2.0 + (pl_b - t_b).abs() * 1.2 + 2.5 * F.relu(pl_a - t_a - 0.010)) * m_foliage
            l_foliage = (l_fol_p.sum() + 0.7 * l_fol_l.sum()) / f_den
        else:
            l_foliage = torch.zeros((), device=pred_rgb.device)

        m_sky = (t_b < -0.035).float()
        if m_sky.sum() >= 64.0:
            sky_den = m_sky.sum().clamp_min(1.0)
            l_sky_p = ((p_a - t_a).abs() * 2.5 + (p_b - t_b).abs() * 2.0 + 2.5 * F.relu(p_a - t_a - 0.008) + 1.5 * (1.0 - cos_ab)) * m_sky
            l_sky_l = ((pl_a - t_a).abs() * 2.0 + (pl_b - t_b).abs() * 1.5 + 2.0 * F.relu(pl_a - t_a - 0.008)) * m_sky
            l_sky = (l_sky_p.sum() + 0.7 * l_sky_l.sum()) / sky_den
        else:
            l_sky = torch.zeros((), device=pred_rgb.device)

        # 8. Edge-preserving gradient structure + smoothness regularization
        px, py = self._grad_xy(pred_rgb)
        tx, ty = self._grad_xy(target_rgb)
        l_grad = 0.5 * (F.l1_loss(px, tx) + F.l1_loss(py, ty))
        l_lut_tv = self._lut_tv(out["delta_lut"])
        l_grid_sp_tv, l_grid_sp_l2, l_grid_luma_tv, l_grid_sp_var = self._grid_smooth_terms(out["bilateral_grid"])

        # 9. Auxiliary 4-class semantic head supervision
        sem_loss_s = -(sem4_src * F.log_softmax(out["sem_logits_src"], dim=1)).sum(dim=1).mean()
        sem_loss_r = -(sem4_ref * F.log_softmax(out["sem_logits_ref"], dim=1)).sum(dim=1).mean()
        l_sem = 0.5 * (sem_loss_s + sem_loss_r)

        # 10. Content-style preset disentanglement (pull style(B_p)<->style(A_p), push style(A_raw/A_q)!=style(A_p))
        pos_mask = (
            (is_identity == 0)
            if is_identity is not None
            else torch.ones(pred_rgb.shape[0], dtype=torch.bool, device=pred_rgb.device)
        )
        sp_mask = (pos_mask & (same_preset_pair == 1)) if same_preset_pair is not None else pos_mask
        if "style_tgt" in out and int(pos_mask.sum().item()) >= 2:
            zs = F.normalize(out["style_src"][pos_mask], dim=-1, eps=1e-6)
            zt = F.normalize(out["style_tgt"][pos_mask], dim=-1, eps=1e-6)
            shift_mag = (target_rgb[pos_mask] - source_rgb[pos_mask]).abs().mean(dim=(1, 2, 3))
            strong_m = (shift_mag >= (6.0 / 255.0)).float()
            l_push = (F.relu((zs * zt).sum(dim=-1) - 0.35) * strong_m).sum() / strong_m.sum().clamp_min(1.0)
            if int(sp_mask.sum().item()) >= 2:
                zr_sp = F.normalize(out["style_ref"][sp_mask], dim=-1, eps=1e-6)
                zt_sp = F.normalize(out["style_tgt"][sp_mask], dim=-1, eps=1e-6)
                l_pull = (1.0 - (zr_sp * zt_sp).sum(dim=-1)).mean()
                if int(zr_sp.shape[0]) >= 4:
                    logits = torch.matmul(zr_sp, zt_sp.t()) / 0.20
                    labels = torch.arange(zr_sp.shape[0], device=zr_sp.device)
                    l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
                else:
                    l_nce = torch.zeros((), device=pred_rgb.device)
            else:
                l_pull = torch.zeros((), device=pred_rgb.device)
                l_nce = torch.zeros((), device=pred_rgb.device)
            l_disentangle = 0.60 * l_pull + 0.40 * l_push + 0.15 * l_nce
        else:
            l_disentangle = torch.zeros((), device=pred_rgb.device)

        total = (
            2.0 * l_oklab
            + 1.0 * l_rgb
            + 1.5 * l_skin
            + 1.20 * l_amp
            + 1.5 * l_hue
            + 2.0 * l_skin_bias
            + 1.2 * l_foliage
            + 1.2 * l_sky
            + 2.2 * l_lut_aux
            + 0.45 * l_grid_e
            + 0.60 * l_grid_sp_tv
            + 3.00 * l_grid_sp_l2
            + 0.60 * l_grid_sp_var
            + 0.8 * l_grad
            + 0.03 * l_lut_tv
            + 0.05 * l_grid_luma_tv
            + 0.12 * l_sem
            + 0.25 * l_disentangle
        )
        return {
            "total": total,
            "oklab": l_oklab.detach(),
            "rgb": l_rgb.detach(),
            "skin": l_skin.detach(),
            "amp": l_amp.detach(),
            "hue": l_hue.detach(),
            "skbias": l_skin_bias.detach(),
            "foliage": l_foliage.detach(),
            "sky": l_sky.detach(),
            "lut_aux": l_lut_aux.detach(),
            "grid_sp_tv": l_grid_sp_tv.detach(),
            "grad": l_grad.detach(),
            "sem": l_sem.detach(),
            "disent": l_disentangle.detach(),
        }
