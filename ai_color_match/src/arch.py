#!/usr/bin/env python3
"""SpatialColorMatchNet/v5 (MobileNetV3-Large): <=25 MB FP32, Erf=0, BN=0, IN=0, GN=0, <25 ms 6T CPU.

Contract (`ai-color-match-v1`):
  - Inputs:
      * `source`    float32 [B, 3, 256, 256] display sRGB in [0, 1]
      * `reference` float32 [B, 3, 256, 256] display sRGB in [0, 1]
  - Outputs:
      * `delta_lut`      float32 [B, 17, 17, 17, 3] R-fastest `[b, g, r, 3]` residual 3D LUT
      * `bilateral_grid` float32 [B, 8, 16, 16, 12]  spatial-luma affine grid `[d_luma, y, x, 12]`
        where channels 0..8 are row-major 3x3 residual matrix `ΔW` and 9..11 are bias `b`.

Hard mathematical invariant:
  - When `source == reference`, `delta_lut == 0` and `bilateral_grid == 0` identically
    by antisymmetric construction (`F(X, X) === Identity`).
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

INPUT_HW = (256, 256)
LUT_SIZE = 17
GRID_D = 8
GRID_H = 16
GRID_W = 16
SCHEMA_VERSION = "ai-color-match-v1"
FORBIDDEN_OPS = (
    "Erf",
    "BatchNormalization",
    "GroupNormalization",
    "InstanceNormalization",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class SpatialColorMatchConfig:
    """Compact <=25 MB FP32 configuration (`v5`: MobileNetV3-Large + 48 basis LUTs + 111D Oklab)."""

    backbone: str = "mobilenet_v3_large"
    lut_size: int = LUT_SIZE
    num_basis_luts: int = 48
    grid_d: int = GRID_D
    grid_h: int = GRID_H
    grid_w: int = GRID_W
    style_dim: int = 256
    global_hidden: int = 96
    spatial_dim: int = 96
    attn_dim: int = 96
    num_sem_classes: int = 4  # [skin, person_hair, sky_water, foliage_bg]
    max_delta_lut: float = 0.45
    max_dw: float = 0.25
    max_db: float = 0.18


def srgb_to_linear_torch(x: torch.Tensor) -> torch.Tensor:
    xc = x.clamp(0.0, 1.0)
    return torch.where(xc <= 0.04045, xc / 12.92, torch.pow((xc + 0.055) / 1.055, 2.4))


def linear_to_srgb_torch(x: torch.Tensor) -> torch.Tensor:
    xc = x.clamp(0.0, 1.0)
    return torch.where(xc <= 0.0031308, xc * 12.92, 1.055 * torch.pow(xc.clamp_min(1e-8), 1.0 / 2.4) - 0.055)


def srgb_to_oklab_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Display sRGB [B, 3, H, W] -> Oklab [B, 3, H, W] (L in ~[0,1], a,b in ~[-0.4,0.4])."""
    lin = srgb_to_linear_torch(rgb)
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    l_lin = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_lin = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_lin = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = torch.pow(l_lin.clamp_min(1e-7), 1.0 / 3.0)
    m_ = torch.pow(m_lin.clamp_min(1e-7), 1.0 / 3.0)
    s_ = torch.pow(s_lin.clamp_min(1e-7), 1.0 / 3.0)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    bv = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return torch.cat([L, a, bv], dim=1)


def oklab_to_srgb_torch(oklab: torch.Tensor) -> torch.Tensor:
    """Oklab [B, 3, H, W] -> display sRGB [0, 1]."""
    L, a, b = oklab[:, 0:1], oklab[:, 1:2], oklab[:, 2:3]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l_lin = l_ * l_ * l_
    m_lin = m_ * m_ * m_
    s_lin = s_ * s_ * s_
    r = +4.0767416621 * l_lin - 3.3077115913 * m_lin + 0.2309699292 * s_lin
    g = -1.2684380046 * l_lin + 2.6097574011 * m_lin - 0.3413193965 * s_lin
    bv = -0.0041960863 * l_lin - 0.7034186147 * m_lin + 1.7076147010 * s_lin
    return linear_to_srgb_torch(torch.cat([r, g, bv], dim=1))


def apply_color_match_controls(
    source_rgb: torch.Tensor,
    matched_rgb: torch.Tensor,
    *,
    strength: float = 1.0,
    tone: float = 1.0,
    color: float = 1.0,
    skin_protect: float = 0.65,
) -> torch.Tensor:
    """Apply user Tone/Color/Strength/SkinProtect sliders in Oklab + chroma skin cone."""
    s = float(max(0.0, min(1.0, strength)))
    t_w = float(max(0.0, min(2.0, tone))) * s
    c_w = float(max(0.0, min(2.0, color))) * s
    if t_w <= 0.0 and c_w <= 0.0:
        return source_rgb

    src_ok = srgb_to_oklab_torch(source_rgb)
    tgt_ok = srgb_to_oklab_torch(matched_rgb)
    s_l, s_a, s_b = src_ok[:, 0:1], src_ok[:, 1:2], src_ok[:, 2:3]
    t_l, t_a, t_b = tgt_ok[:, 0:1], tgt_ok[:, 1:2], tgt_ok[:, 2:3]

    hue = torch.atan2(s_b, s_a)
    chroma = torch.sqrt(s_a * s_a + s_b * s_b + 1e-8)
    in_cone = ((hue >= 0.15) & (hue <= 1.15) & (chroma >= 0.02) & (chroma <= 0.16) & (s_l >= 0.25) & (s_l <= 0.92)).float()
    sp_damp = 1.0 - float(max(0.0, min(1.0, skin_protect))) * 0.45 * in_cone

    out_l = (s_l + (t_l - s_l) * t_w).clamp(0.0, 1.0)
    out_a = s_a + (t_a - s_a) * c_w * sp_damp
    out_b = s_b + (t_b - s_b) * c_w * sp_damp
    return oklab_to_srgb_torch(torch.cat([out_l, out_a, out_b], dim=1))


def _conv_bn_relu(ci: int, co: int, k: int = 3, s: int = 1, g: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(ci, co, k, stride=s, padding=k // 2, groups=g, bias=False),
        nn.BatchNorm2d(co),
        nn.ReLU(inplace=False),
    )


def build_identity_lut(size: int = LUT_SIZE) -> torch.Tensor:
    """Identity 3D LUT [1, size, size, size, 3] with R-fastest layout `[b, g, r, 3]`."""
    coords = torch.linspace(0.0, 1.0, size, dtype=torch.float32)
    b, g, r = torch.meshgrid(coords, coords, coords, indexing="ij")
    lut = torch.stack([r, g, b], dim=-1)
    return lut.unsqueeze(0)


def sample_lut_3d_tetra_torch(lut_table: torch.Tensor, srgb: torch.Tensor) -> torch.Tensor:
    """Exact 6-tetrahedra 3D LUT interpolation in `[b, g, r, 3]` R-fastest layout."""
    bsz, n, _, _, _ = lut_table.shape
    _, _, h, w = srgb.shape
    scaled = srgb.clamp(0.0, 1.0) * float(n - 1)
    r_s = scaled[:, 0].reshape(bsz, -1)
    g_s = scaled[:, 1].reshape(bsz, -1)
    b_s = scaled[:, 2].reshape(bsz, -1)

    r0 = torch.floor(r_s).long().clamp(0, n - 1)
    g0 = torch.floor(g_s).long().clamp(0, n - 1)
    b0 = torch.floor(b_s).long().clamp(0, n - 1)
    r1 = (r0 + 1).clamp(max=n - 1)
    g1 = (g0 + 1).clamp(max=n - 1)
    b1 = (b0 + 1).clamp(max=n - 1)

    fr = r_s - r0.float()
    fg = g_s - g0.float()
    fb = b_s - b0.float()

    flat_lut = lut_table.reshape(bsz, n * n * n, 3)

    def _at(ri: torch.Tensor, gi: torch.Tensor, bi: torch.Tensor) -> torch.Tensor:
        idx = ri + (gi + bi * n) * n
        return torch.gather(flat_lut, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

    c000 = _at(r0, g0, b0)
    c111 = _at(r1, g1, b1)
    c100 = _at(r1, g0, b0)
    c110 = _at(r1, g1, b0)
    c101 = _at(r1, g0, b1)
    c001 = _at(r0, g0, b1)
    c011 = _at(r0, g1, b1)
    c010 = _at(r0, g1, b0)

    cond_rg = fr >= fg
    cond_gb = fg >= fb
    cond_rb = fr >= fb
    cond_bg = fb > fg
    cond_br = fb > fr

    m1 = cond_rg & cond_gb
    m2 = cond_rg & (~cond_gb) & cond_rb
    m3 = cond_rg & (~cond_gb) & (~cond_rb)
    m4 = (~cond_rg) & cond_bg
    m5 = (~cond_rg) & (~cond_bg) & cond_br
    m6 = (~cond_rg) & (~cond_bg) & (~cond_br)

    def _sel(c_a1, c_a2, c_a3, c_a4, c_a5, c_a6) -> torch.Tensor:
        return (
            m1.unsqueeze(-1) * c_a1
            + m2.unsqueeze(-1) * c_a2
            + m3.unsqueeze(-1) * c_a3
            + m4.unsqueeze(-1) * c_a4
            + m5.unsqueeze(-1) * c_a5
            + m6.unsqueeze(-1) * c_a6
        )

    c_a = _sel(c100, c100, c001, c001, c010, c010)
    c_b = _sel(c110, c101, c101, c011, c011, c110)

    def _sel1(v1, v2, v3, v4, v5, v6) -> torch.Tensor:
        return m1 * v1 + m2 * v2 + m3 * v3 + m4 * v4 + m5 * v5 + m6 * v6

    wa = _sel1(fr - fg, fr - fb, fb - fr, fb - fg, fg - fb, fg - fr)
    wb = _sel1(fg - fb, fb - fg, fr - fg, fg - fr, fb - fr, fr - fb)
    wc = _sel1(fb, fg, fg, fr, fr, fb)
    w0 = 1.0 - wa - wb - wc

    out = c000 * w0.unsqueeze(-1) + c_a * wa.unsqueeze(-1) + c_b * wb.unsqueeze(-1) + c111 * wc.unsqueeze(-1)
    return out.clamp(0.0, 1.0).transpose(1, 2).reshape(bsz, 3, h, w)


def sample_bilateral_grid_torch(grid: torch.Tensor, srgb_guide: torch.Tensor) -> torch.Tensor:
    """Trilinearly slice `grid` `[B, D, GH, GW, 12]` using `(u, v, luma(srgb_guide))`."""
    bsz, gd, gh, gw, _ = grid.shape
    _, _, h, w = srgb_guide.shape
    luma = (0.2126 * srgb_guide[:, 0] + 0.7152 * srgb_guide[:, 1] + 0.0722 * srgb_guide[:, 2]).clamp(0.0, 1.0)
    ys = (torch.arange(h, device=srgb_guide.device, dtype=srgb_guide.dtype) + 0.5) / float(h)
    xs = (torch.arange(w, device=srgb_guide.device, dtype=srgb_guide.dtype) + 0.5) / float(w)
    gy = (ys * float(gh) - 0.5).clamp(0.0, float(gh - 1)).view(1, h, 1).expand(bsz, h, w)
    gx = (xs * float(gw) - 0.5).clamp(0.0, float(gw - 1)).view(1, 1, w).expand(bsz, h, w)
    gz = luma * float(gd - 1)

    nx = (gx / float(gw - 1)) * 2.0 - 1.0
    ny = (gy / float(gh - 1)) * 2.0 - 1.0
    nz = (gz / float(gd - 1)) * 2.0 - 1.0
    coords = torch.stack([nx, ny, nz], dim=-1).unsqueeze(1)
    grid_5d = grid.permute(0, 4, 1, 2, 3).contiguous()
    sampled = F.grid_sample(grid_5d, coords, mode="bilinear", padding_mode="border", align_corners=True)
    return sampled.squeeze(2)


def render_lut_only(source_rgb: torch.Tensor, delta_lut: torch.Tensor) -> torch.Tensor:
    """Apply only the global 17³ residual 3D LUT (used for direct LUT supervision)."""
    id_lut = build_identity_lut(delta_lut.shape[1]).to(device=delta_lut.device, dtype=delta_lut.dtype)
    lut_table = (id_lut + delta_lut).clamp(0.0, 1.0)
    return sample_lut_3d_tetra_torch(lut_table, source_rgb)


def render_spatial_color_match(
    source_rgb: torch.Tensor,
    delta_lut: torch.Tensor,
    bilateral_grid: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable renderer combining 3D residual LUT and bilateral affine grid."""
    id_lut = build_identity_lut(delta_lut.shape[1]).to(device=delta_lut.device, dtype=delta_lut.dtype)
    lut_table = (id_lut + delta_lut).clamp(0.0, 1.0)
    c_lut = sample_lut_3d_tetra_torch(lut_table, source_rgb)
    aff = sample_bilateral_grid_torch(bilateral_grid, source_rgb)
    r, g, b = c_lut[:, 0:1], c_lut[:, 1:2], c_lut[:, 2:3]
    out_r = r + aff[:, 0:1] * r + aff[:, 1:2] * g + aff[:, 2:3] * b + aff[:, 9:10]
    out_g = g + aff[:, 3:4] * r + aff[:, 4:5] * g + aff[:, 5:6] * b + aff[:, 10:11]
    out_b = b + aff[:, 6:7] * r + aff[:, 7:8] * g + aff[:, 8:9] * b + aff[:, 11:12]
    return torch.cat([out_r, out_g, out_b], dim=1).clamp(0.0, 1.0)


class OklabSoftHistogram(nn.Module):
    """Differentiable Oklab 111D feature: 1D soft hists + luma-zone anchors + 12 2D hue sectors + 4 semantic anchors."""

    def __init__(self, bins: int = 12) -> None:
        super().__init__()
        self.bins = int(bins)
        self.register_buffer("c_l", torch.linspace(0.05, 0.95, bins, dtype=torch.float32), persistent=False)
        self.register_buffer("c_ab", torch.linspace(-0.30, 0.30, bins, dtype=torch.float32), persistent=False)
        angles = [2.0 * math.pi * k / 12.0 for k in range(12)]
        axes = torch.tensor([[math.cos(t), math.sin(t)] for t in angles], dtype=torch.float32)
        self.register_buffer("hue_axes", axes, persistent=False)
        self.w_l = float(0.90 / max(1, bins - 1))
        self.w_ab = float(0.60 / max(1, bins - 1))

    def _hist_1d(self, ch: torch.Tensor, centers: torch.Tensor, width: float) -> torch.Tensor:
        c = centers.to(device=ch.device, dtype=ch.dtype).view(1, self.bins, 1)
        return (1.0 - torch.abs(ch - c) / width).clamp(min=0.0).mean(dim=2)

    def forward(self, rgb: torch.Tensor, sem_probs16: torch.Tensor) -> torch.Tensor:
        rgb64 = F.avg_pool2d(rgb, kernel_size=4, stride=4)
        oklab = srgb_to_oklab_torch(rgb64)
        bsz = oklab.shape[0]
        flat = oklab.flatten(2)
        h_l = self._hist_1d(flat[:, 0:1], self.c_l, self.w_l)
        h_a = self._hist_1d(flat[:, 1:2], self.c_ab, self.w_ab)
        h_b = self._hist_1d(flat[:, 2:3], self.c_ab, self.w_ab)

        mean_g = flat.mean(dim=2)
        std_g = ((flat - mean_g.unsqueeze(-1)).square().mean(dim=2) + 1e-5).sqrt()
        y = flat[:, 0:1].clamp(0.0, 1.0)
        w_dark = (1.0 - y) * (1.0 - y)
        w_mid = (4.0 * y * (1.0 - y)).clamp(0.0, 1.0)
        w_light = y * y
        mean_dark = (flat * w_dark).mean(dim=2) / w_dark.mean(dim=2).clamp_min(1e-3)
        mean_mid = (flat * w_mid).mean(dim=2) / w_mid.mean(dim=2).clamp_min(1e-3)
        mean_light = (flat * w_light).mean(dim=2) / w_light.mean(dim=2).clamp_min(1e-3)

        # 12 Joint 2D Oklab hue sectors (12 + 36 = 48D)
        a_ch, b_ch = flat[:, 1:2], flat[:, 2:3]
        chroma = torch.sqrt(a_ch * a_ch + b_ch * b_ch + 1e-6)
        ua = a_ch / chroma
        ub = b_ch / chroma
        axes = self.hue_axes.to(device=flat.device, dtype=flat.dtype)
        dots = ua * axes[:, 0].view(1, 12, 1) + ub * axes[:, 1].view(1, 12, 1)
        c_gate = (chroma / 0.03).clamp(0.0, 1.0)
        w_sec = ((dots - 0.5) * 2.0).clamp(0.0, 1.0) * c_gate
        sec_mass = w_sec.mean(dim=2)
        sec_lab = (
            torch.bmm(w_sec, flat.transpose(1, 2))
            / w_sec.sum(dim=2, keepdim=True).clamp_min(1e-3)
        ).reshape(bsz, 36)

        ok16 = F.avg_pool2d(oklab, kernel_size=4, stride=4).flatten(2)
        sem_flat = sem_probs16.flatten(2)
        sem_mass = sem_flat.sum(dim=2, keepdim=True).clamp_min(1e-3)
        reg_means = torch.bmm(sem_flat, ok16.transpose(1, 2)) / sem_mass
        reg_flat = reg_means.reshape(bsz, -1)

        return torch.cat(
            [h_l, h_a, h_b, mean_g, std_g, mean_dark, mean_mid, mean_light, sec_mass, sec_lab, reg_flat],
            dim=1,
        )


class SpatialColorMatchNet(nn.Module):
    """Lightweight antisymmetric spatial color-matching network (`MobileNetV3-Large` v5)."""

    def __init__(
        self,
        cfg: SpatialColorMatchConfig | None = None,
        *,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg or SpatialColorMatchConfig()

        weights = tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = tvm.mobilenet_v3_large(weights=weights)
        self.stem_to_16 = backbone.features[:13]       # s16: 112ch @ 16x16
        self.stage_16_to_32 = backbone.features[13:16]  # s32: 160ch @ 8x8
        c16_ch = 112
        pooled_ch = 320  # mean (160) + std (160)

        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        self.sem_head = nn.Sequential(
            _conv_bn_relu(c16_ch, 64, k=1),
            nn.Conv2d(64, self.cfg.num_sem_classes, kernel_size=1, bias=True),
        )
        self.hist = OklabSoftHistogram(bins=12)
        hist_dim = 12 * 3 + 3 * 5 + 12 + 36 + 4 * 3  # 111

        self.style_proj = nn.Sequential(
            nn.Linear(pooled_ch + hist_dim, 320),
            nn.SiLU(inplace=False),
            nn.Linear(320, self.cfg.style_dim),
        )

        gh = self.cfg.global_hidden
        self.global_proj = nn.Linear(self.cfg.style_dim, gh, bias=False)
        self.global_delta_mlp = nn.Sequential(
            nn.Linear(self.cfg.style_dim * 3, 128),
            nn.SiLU(inplace=False),
            nn.Linear(128, gh, bias=False),
        )
        nn.init.normal_(self.global_delta_mlp[-1].weight, mean=0.0, std=1e-3)

        self.lut_coeff = nn.Linear(gh, self.cfg.num_basis_luts, bias=False)
        basis = torch.zeros(
            self.cfg.num_basis_luts,
            self.cfg.lut_size,
            self.cfg.lut_size,
            self.cfg.lut_size,
            3,
            dtype=torch.float32,
        )
        nn.init.normal_(basis, std=0.02)
        self.basis_luts = nn.Parameter(basis)

        sdim = self.cfg.spatial_dim
        self.sp_proj = _conv_bn_relu(c16_ch + self.cfg.num_sem_classes + 6, sdim, k=1)
        self.q_proj = nn.Conv2d(sdim, self.cfg.attn_dim, kernel_size=1, bias=False)
        self.k_proj = nn.Conv2d(sdim, self.cfg.attn_dim, kernel_size=1, bias=False)
        self.v_proj = nn.Conv2d(sdim, sdim, kernel_size=1, bias=False)
        self.sp_scale = float(12.0)

        grid_ch = self.cfg.grid_d * 12
        self.grid_head = nn.Sequential(
            nn.Conv2d(sdim + gh, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=False),
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            nn.ReLU(inplace=False),
            nn.Conv2d(128, grid_ch, kernel_size=1, bias=False),
        )
        nn.init.normal_(self.grid_head[-1].weight, mean=0.0, std=1e-3)

    def backbone_parameters(self) -> list[nn.Parameter]:
        """Return MobileNetV3-Large backbone parameters for differential LR scheduling."""
        return list(self.stem_to_16.parameters()) + list(self.stage_16_to_32.parameters())

    def _encode_one(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        norm_rgb = (rgb - self.im_mean.to(dtype=rgb.dtype)) / self.im_std.to(dtype=rgb.dtype)
        c16 = self.stem_to_16(norm_rgb)
        c32 = self.stage_16_to_32(c16)
        m32 = c32.mean(dim=(2, 3))
        s32 = ((c32 - m32.unsqueeze(-1).unsqueeze(-1)).square().mean(dim=(2, 3)) + 1e-5).sqrt()
        pooled32 = torch.cat([m32, s32], dim=1)

        sem_logits = self.sem_head(c16)
        sem_probs = F.softmax(sem_logits, dim=1)
        hist_feat = self.hist(rgb, sem_probs)
        style_code = self.style_proj(torch.cat([pooled32, hist_feat], dim=1))
        rgb16 = F.avg_pool2d(rgb, kernel_size=16, stride=16)
        ok16 = srgb_to_oklab_torch(rgb16)
        y16 = ok16[:, 0:1].clamp(0.0, 1.0)
        tone3_16 = torch.cat([(1.0 - y16) ** 2, (4.0 * y16 * (1.0 - y16)).clamp(0.0, 1.0), y16 ** 2], dim=1)
        sp_feat = self.sp_proj(torch.cat([c16, sem_probs, ok16, tone3_16], dim=1))
        return {
            "style": style_code,
            "sp_feat": sp_feat,
            "sem_logits": sem_logits,
        }

    def _cosine_cross_ctx(self, sp_q: torch.Tensor, sp_kv: torch.Tensor) -> torch.Tensor:
        bsz, _, h, w = sp_q.shape
        q = F.normalize(self.q_proj(sp_q).flatten(2), dim=1, eps=1e-6)
        k = F.normalize(self.k_proj(sp_kv).flatten(2), dim=1, eps=1e-6)
        v = self.v_proj(sp_kv).flatten(2)
        logits = torch.bmm(q.transpose(1, 2), k) * self.sp_scale
        attn = F.softmax(logits, dim=-1)
        ctx = torch.bmm(v, attn.transpose(1, 2)).reshape(bsz, -1, h, w)
        return ctx

    def forward_with_aux(
        self,
        source: torch.Tensor,
        reference: torch.Tensor,
        target_for_style: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = source.shape[0]
        if target_for_style is not None:
            both = torch.cat([source, reference, target_for_style], dim=0)
            enc = self._encode_one(both)
            gs = enc["style"][:bsz]
            gr = enc["style"][bsz : 2 * bsz]
            gt = enc["style"][2 * bsz :]
        else:
            both = torch.cat([source, reference], dim=0)
            enc = self._encode_one(both)
            gs, gr = enc["style"][:bsz], enc["style"][bsz:]
            gt = None
        sp_s, sp_r = enc["sp_feat"][:bsz], enc["sp_feat"][bsz : 2 * bsz]
        sem_s, sem_r = enc["sem_logits"][:bsz], enc["sem_logits"][bsz : 2 * bsz]

        q = self.global_proj(gr) - self.global_proj(gs)
        d_sr = self.global_delta_mlp(torch.cat([gs, gr, gr - gs], dim=1))
        d_rs = self.global_delta_mlp(torch.cat([gr, gs, gs - gr], dim=1))
        d_global = q + 0.5 * (d_sr - d_rs)

        w_lut = self.lut_coeff(d_global)
        basis_flat = self.basis_luts.view(self.cfg.num_basis_luts, -1)
        raw_lut = torch.matmul(w_lut, basis_flat).view(
            bsz, self.cfg.lut_size, self.cfg.lut_size, self.cfg.lut_size, 3
        )
        delta_lut = self.cfg.max_delta_lut * torch.tanh(raw_lut)

        ctx_sr = self._cosine_cross_ctx(sp_s, sp_r)
        ctx_ss = self._cosine_cross_ctx(sp_s, sp_s)
        delta_sp = ctx_sr - ctx_ss
        d_global_map = d_global.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.cfg.grid_h, self.cfg.grid_w)
        raw_grid = self.grid_head(torch.cat([delta_sp, d_global_map], dim=1))

        raw_grid = raw_grid.view(bsz, self.cfg.grid_d, 12, self.cfg.grid_h, self.cfg.grid_w).permute(0, 1, 3, 4, 2)
        dw = self.cfg.max_dw * torch.tanh(raw_grid[..., :9])
        db = self.cfg.max_db * torch.tanh(raw_grid[..., 9:])
        bilateral_grid = torch.cat([dw, db], dim=-1).contiguous()

        out: dict[str, torch.Tensor] = {
            "delta_lut": delta_lut,
            "bilateral_grid": bilateral_grid,
            "style_src": gs,
            "style_ref": gr,
            "sem_logits_src": sem_s,
            "sem_logits_ref": sem_r,
        }
        if gt is not None:
            out["style_tgt"] = gt
        return out

    def forward(self, source: torch.Tensor, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        res = self.forward_with_aux(source, reference)
        return res["delta_lut"], res["bilateral_grid"]


def _fuse_conv_bn_fp64(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    fused = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        padding_mode=conv.padding_mode,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)

    w = conv.weight.detach().to(torch.float64)
    b = (
        conv.bias.detach().to(torch.float64)
        if conv.bias is not None
        else torch.zeros(conv.out_channels, dtype=torch.float64, device=w.device)
    )
    mean = bn.running_mean.detach().to(torch.float64)
    var = bn.running_var.detach().to(torch.float64)
    gamma = bn.weight.detach().to(torch.float64) if bn.weight is not None else torch.ones(conv.out_channels, dtype=torch.float64, device=w.device)
    beta = bn.bias.detach().to(torch.float64) if bn.bias is not None else torch.zeros(conv.out_channels, dtype=torch.float64, device=w.device)
    scale = gamma * torch.rsqrt(var + float(bn.eps))
    with torch.no_grad():
        fused.weight.copy_((w * scale.reshape(-1, 1, 1, 1)).to(conv.weight.dtype))
        fused.bias.copy_(((b - mean) * scale + beta).to(conv.weight.dtype))
    return fused


def fold_all_conv_bn(module: nn.Module) -> nn.Module:
    """Fold all BatchNorm2d layers cleanly into preceding Conv2d layers in FP64."""
    m = copy.deepcopy(module).eval().cpu()

    def _fuse_seq(seq: nn.Sequential) -> nn.Sequential:
        layers = list(seq.children())
        new_layers: list[nn.Module] = []
        i = 0
        while i < len(layers):
            if i + 1 < len(layers) and isinstance(layers[i], nn.Conv2d) and isinstance(layers[i + 1], nn.BatchNorm2d):
                new_layers.append(_fuse_conv_bn_fp64(layers[i], layers[i + 1]))
                i += 2
            elif isinstance(layers[i], nn.Sequential):
                new_layers.append(_fuse_seq(layers[i]))
                i += 1
            else:
                _fuse_recursive(layers[i])
                new_layers.append(layers[i])
                i += 1
        return nn.Sequential(*new_layers)

    def _fuse_recursive(mod: nn.Module) -> None:
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Sequential):
                setattr(mod, name, _fuse_seq(child))
            else:
                _fuse_recursive(child)

    _fuse_recursive(m)
    rem_bn = [n for n, sub in m.named_modules() if isinstance(sub, nn.BatchNorm2d)]
    if rem_bn:
        raise RuntimeError(f"Unfolded BatchNorm2d remain: {rem_bn}")
    return m


def benchmark_onnx_6t_cpu(onnx_path: Path, warmup: int = 4, iters: int = 20) -> dict[str, float]:
    """Measure CPU ORT 6-thread p50/p95 inference latency."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1234)
    src = rng.uniform(0.0, 1.0, size=(1, 3, INPUT_HW[0], INPUT_HW[1])).astype(np.float32)
    ref = rng.uniform(0.0, 1.0, size=(1, 3, INPUT_HW[0], INPUT_HW[1])).astype(np.float32)
    for _ in range(warmup):
        sess.run(["delta_lut", "bilateral_grid"], {"source": src, "reference": ref})
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(["delta_lut", "bilateral_grid"], {"source": src, "reference": ref})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "cpu6t_p50_ms": float(np.percentile(arr, 50)),
        "cpu6t_p95_ms": float(np.percentile(arr, 95)),
        "cpu6t_mean_ms": float(arr.mean()),
        "cpu6t_min_ms": float(arr.min()),
    }


@torch.no_grad()
def export_ai_color_match_onnx(
    model: SpatialColorMatchNet,
    out_path: Path,
    *,
    checkpoint_sha256: str = "0" * 64,
    extra_meta: dict[str, Any] | None = None,
    run_bench: bool = True,
) -> dict[str, Any]:
    """Export BN-folded pure FP32 ONNX model and verify ORT parity & invariants."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    folded = fold_all_conv_bn(model)
    folded.eval()

    rng = np.random.default_rng(42)
    src_np = rng.uniform(0.0, 1.0, size=(1, 3, INPUT_HW[0], INPUT_HW[1])).astype(np.float32)
    ref_np = rng.uniform(0.0, 1.0, size=(1, 3, INPUT_HW[0], INPUT_HW[1])).astype(np.float32)
    src_t = torch.from_numpy(src_np)
    ref_t = torch.from_numpy(ref_np)

    orig_cpu = copy.deepcopy(model).eval().cpu()
    ref_lut, ref_grid = orig_cpu(src_t, ref_t)
    ref_lut_np, ref_grid_np = ref_lut.numpy(), ref_grid.numpy()

    export_kwargs: dict[str, Any] = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["source", "reference"],
        output_names=["delta_lut", "bilateral_grid"],
    )
    try:
        torch.onnx.export(folded, (src_t, ref_t), str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(folded, (src_t, ref_t), str(out_path), **export_kwargs)

    proto = onnx.load(str(out_path))
    meta = {
        "schema_version": SCHEMA_VERSION,
        "layout": "NCHW",
        "dtype": "float32",
        "rgb_order": "RGB",
        "input_hw": list(INPUT_HW),
        "lut_size": LUT_SIZE,
        "grid_shape": [GRID_D, GRID_H, GRID_W, 12],
        "checkpoint_sha256": checkpoint_sha256,
        "strict_fp32_required": True,
        "arch_config": asdict(model.cfg),
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if extra_meta:
        meta.update(extra_meta)
    for k, v in meta.items():
        entry = proto.metadata_props.add()
        entry.key = str(k)
        entry.value = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    onnx.save(proto, str(out_path))
    onnx.checker.check_model(str(out_path), full_check=True)

    op_counts = Counter(n.op_type for n in proto.graph.node)
    forbidden_found = {op: op_counts[op] for op in FORBIDDEN_OPS if op_counts.get(op, 0) > 0}
    if forbidden_found:
        raise RuntimeError(f"Forbidden ONNX ops detected: {forbidden_found}")

    for inp in proto.graph.input:
        if inp.type.tensor_type.elem_type != TensorProto.FLOAT:
            raise RuntimeError(f"Input {inp.name} must be FP32")
    for out_t in proto.graph.output:
        if out_t.type.tensor_type.elem_type != TensorProto.FLOAT:
            raise RuntimeError(f"Output {out_t.name} must be FP32")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_path), sess_options=opts, providers=["CPUExecutionProvider"])
    ort_lut, ort_grid = sess.run(["delta_lut", "bilateral_grid"], {"source": src_np, "reference": ref_np})
    if ort_lut.shape != (1, LUT_SIZE, LUT_SIZE, LUT_SIZE, 3):
        raise RuntimeError(f"Unexpected delta_lut shape: {ort_lut.shape}")
    if ort_grid.shape != (1, GRID_D, GRID_H, GRID_W, 12):
        raise RuntimeError(f"Unexpected bilateral_grid shape: {ort_grid.shape}")
    if not (np.isfinite(ort_lut).all() and np.isfinite(ort_grid).all()):
        raise RuntimeError("Non-finite ONNX output")

    ort_max_abs = float(max(np.abs(ort_lut - ref_lut_np).max(), np.abs(ort_grid - ref_grid_np).max()))
    id_lut, id_grid = sess.run(["delta_lut", "bilateral_grid"], {"source": src_np, "reference": src_np})
    self_ref_max = float(max(np.abs(id_lut).max(), np.abs(id_grid).max()))

    five_skin_tones = {
        "deep": (86, 58, 46),
        "tan": (142, 102, 82),
        "warm": (184, 144, 118),
        "mid": (206, 170, 148),
        "fair": (234, 210, 196),
    }
    flat_dc_max_u8 = 0.0
    for _, rgb_u8 in five_skin_tones.items():
        patch = np.zeros((1, 3, INPUT_HW[0], INPUT_HW[1]), dtype=np.float32)
        for c in range(3):
            patch[:, c] = rgb_u8[c] / 255.0
        dl, bg = sess.run(["delta_lut", "bilateral_grid"], {"source": patch, "reference": patch})
        rendered = render_spatial_color_match(torch.from_numpy(patch), torch.from_numpy(dl), torch.from_numpy(bg)).numpy()
        flat_dc_max_u8 = max(flat_dc_max_u8, float(np.abs(rendered - patch).max() * 255.0))

    size_bytes = out_path.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    params = sum(p.numel() for p in folded.parameters())

    report: dict[str, Any] = {
        "onnx_path": str(out_path),
        "onnx_sha256": sha256_file(out_path),
        "params": int(params),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_mb, 3),
        "erf_count": int(op_counts.get("Erf", 0)),
        "bn_count": int(op_counts.get("BatchNormalization", 0)),
        "in_count": int(op_counts.get("InstanceNormalization", 0)),
        "gn_count": int(op_counts.get("GroupNormalization", 0)),
        "ort_max_abs_diff": ort_max_abs,
        "self_ref_max_abs": self_ref_max,
        "flat_skin_dc_max_u8": flat_dc_max_u8,
        "top_ops": dict(op_counts.most_common(12)),
    }
    if run_bench:
        report.update(benchmark_onnx_6t_cpu(out_path))
    return report
