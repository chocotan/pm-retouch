#!/usr/bin/env python3
"""Multi-term loss and skin-tone invariant palette for `ai_color_match`."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .arch import srgb_to_oklab_torch

SKIN_RGB_01 = (
    (86.0 / 255.0, 58.0 / 255.0, 46.0 / 255.0),
    (142.0 / 255.0, 102.0 / 255.0, 82.0 / 255.0),
    (184.0 / 255.0, 144.0 / 255.0, 118.0 / 255.0),
    (206.0 / 255.0, 170.0 / 255.0, 148.0 / 255.0),
    (234.0 / 255.0, 210.0 / 255.0, 196.0 / 255.0),
)


class SpatialColorMatchLoss(nn.Module):
    """Balanced multi-term loss for spatial 3D LUT + bilateral grid color transfer."""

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
    def _grid_tv(grid: torch.Tensor) -> torch.Tensor:
        dd = (grid[:, 1:] - grid[:, :-1]).abs().mean()
        dy = (grid[:, :, 1:] - grid[:, :, :-1]).abs().mean()
        dx = (grid[:, :, :, 1:] - grid[:, :, :, :-1]).abs().mean()
        return (dd + dy + dx) / 3.0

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
        is_weak_style: torch.Tensor,
        is_identity: torch.Tensor | None = None,
        petal_z_src: torch.Tensor | None = None,
        petal_z_ref: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del is_weak_style  # amplitude lock uniformly covers all active >=3 u8 pixels
        ok_w = self.oklab_w.to(device=pred_rgb.device)
        pred_ok = srgb_to_oklab_torch(pred_rgb)
        tgt_ok = srgb_to_oklab_torch(target_rgb)

        # 1. Primary perceptual Oklab + sRGB L1 reconstruction
        l_oklab = ((pred_ok - tgt_ok).abs() * ok_w).mean()
        l_rgb = F.l1_loss(pred_rgb, target_rgb)

        # 2. Portrait skin fidelity emphasis
        skin_sum = skin_mask.sum().clamp_min(1.0)
        l_skin = (((pred_ok - tgt_ok).abs() * ok_w) * skin_mask).sum() / (skin_sum * 3.0)

        # 3. Active-pixel amplitude ratio lock (matches >= 3 u8 active mask)
        act = ((target_rgb - source_rgb).abs().amax(dim=1, keepdim=True) >= (3.0 / 255.0)).float()
        act_sum = act.sum(dim=(1, 2, 3))
        if is_identity is not None:
            active_m = ((is_identity == 0) & (act_sum >= 64.0)).float()
        else:
            active_m = (act_sum >= 64.0).float()
        if active_m.sum() > 0:
            d_pred_act = ((pred_rgb - source_rgb).abs() * act).sum(dim=(1, 2, 3)) / (act_sum * 3.0).clamp_min(1.0)
            d_tgt_act = ((target_rgb - source_rgb).abs() * act).sum(dim=(1, 2, 3)) / (act_sum * 3.0).clamp_min(1.0)
            ratio = d_pred_act / d_tgt_act.clamp_min(0.012)
            l_amp = (F.smooth_l1_loss(ratio, torch.ones_like(ratio), reduction="none") * active_m).sum() / active_m.sum().clamp_min(1.0)
        else:
            l_amp = torch.zeros((), device=pred_rgb.device)

        # 4. Edge-preserving gradient structure loss
        px, py = self._grad_xy(pred_rgb)
        tx, ty = self._grad_xy(target_rgb)
        l_grad = 0.5 * (F.l1_loss(px, tx) + F.l1_loss(py, ty))

        # 5. Smoothness regularization on 3D LUT and bilateral affine grid
        l_reg = self._lut_tv(out["delta_lut"]) + self._grid_tv(out["bilateral_grid"])

        # 6. Auxiliary 4-class semantic head supervision
        sem_loss_s = -(sem4_src * F.log_softmax(out["sem_logits_src"], dim=1)).sum(dim=1).mean()
        sem_loss_r = -(sem4_ref * F.log_softmax(out["sem_logits_ref"], dim=1)).sum(dim=1).mean()
        l_sem = 0.5 * (sem_loss_s + sem_loss_r)

        # 7. Online PETAL 1024-D style embedding relational + cosine distillation
        if petal_z_src is not None and petal_z_ref is not None and "petal_src" in out:
            ps = F.normalize(out["petal_src"], dim=-1)
            pr = F.normalize(out["petal_ref"], dim=-1)
            cos_loss = 0.5 * (
                (1.0 - (ps * petal_z_src).sum(dim=-1)).mean()
                + (1.0 - (pr * petal_z_ref).sum(dim=-1)).mean()
            )
            if ps.shape[0] >= 2:
                s_all = torch.cat([ps, pr], dim=0)
                t_all = torch.cat([petal_z_src, petal_z_ref], dim=0)
                rel_loss = F.mse_loss(s_all @ s_all.t(), t_all @ t_all.t())
            else:
                rel_loss = torch.zeros((), device=pred_rgb.device)
            l_kd = cos_loss + 2.0 * rel_loss
        else:
            l_kd = torch.zeros((), device=pred_rgb.device)

        total = (
            2.0 * l_oklab
            + 1.0 * l_rgb
            + 1.5 * l_skin
            + 1.20 * l_amp
            + 0.8 * l_grad
            + 0.03 * l_reg
            + 0.12 * l_sem
            + 0.20 * l_kd
        )
        return {
            "total": total,
            "oklab": l_oklab.detach(),
            "rgb": l_rgb.detach(),
            "skin": l_skin.detach(),
            "amp": l_amp.detach(),
            "grad": l_grad.detach(),
            "reg": l_reg.detach(),
            "sem": l_sem.detach(),
            "kd": l_kd.detach(),
        }
