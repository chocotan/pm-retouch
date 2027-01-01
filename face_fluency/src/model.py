"""Lightweight non-collapsing Pre-Act Residual U-Net (`ContourFlowUNet`).

100% ABI-compatible with PixelMaster's `face_fluency_flow.onnx`:
  - Input:  `input` `[1, 4, 512, 512]` FP32 (RGB [-1, 1] + 45-pt contour ring x fg [0, 1])
  - Output: `flow`  `[1, 2, 512, 512]` FP32 (half-canvas backward displacement, `1.0 = 256 px512`)
  - Hygiene: `Erf = 0`, `BatchNormalization = 0`, `InstanceNormalization = 0`, `GroupNormalization = 0`
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


class PreActResBlock(nn.Module):
    """Pre-activation residual block with zero normalization layers (tile/CPU/ORT friendly)."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=True)
        pad = dilation
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=pad, dilation=dilation, bias=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=True)
        self.act = nn.LeakyReLU(0.1, inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(x))
        h = self.conv2(self.act(h))
        return self.skip(x) + h


class LiteCBAM(nn.Module):
    """Lightweight Channel + Spatial Attention (static-shape friendly, no BN/Erf)."""

    def __init__(self, channels: int, spatial_hw: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.max_pool = nn.MaxPool2d(spatial_hw)
        self.reduce = nn.Conv2d(channels, mid, 1, bias=True)
        self.expand = nn.Conv2d(mid, channels, 1, bias=True)
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=True)

    def _mlp(self, z: torch.Tensor) -> torch.Tensor:
        return self.expand(F.relu(self.reduce(z)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self._mlp(self.max_pool(x))
        a = self._mlp(x.mean(dim=(2, 3), keepdim=True))
        ch_att = torch.sigmoid(m + a)
        u = x * ch_att
        sp_in = torch.cat([u.amax(dim=1, keepdim=True), u.mean(dim=1, keepdim=True)], dim=1)
        sp_att = torch.sigmoid(self.spatial(sp_in))
        return u * sp_att


class LiteSASA(nn.Module):
    """Row-normalized, normalization-free Structure Affinity Self-Attention at 16x16 bottleneck."""

    def __init__(self, channels: int, struct_channels: int = 4) -> None:
        super().__init__()
        self.d_k = max(16, channels // 8)
        self.scale = self.d_k ** -0.5
        self.q_conv = nn.Conv2d(channels, self.d_k, 1, bias=True)
        self.k_conv = nn.Conv2d(channels, self.d_k, 1, bias=True)
        self.v_conv = nn.Conv2d(channels, channels, 1, bias=True)
        self.g_conv = nn.Conv2d(struct_channels, self.d_k, 1, bias=True)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, struct_y: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        q = self.q_conv(x).view(b, self.d_k, n).transpose(1, 2)  # [B, N, d_k]
        k = self.k_conv(x).view(b, self.d_k, n)                   # [B, d_k, N]
        att = torch.bmm(q, k) * self.scale                        # [B, N, N]
        att = att - att.mean(dim=(1, 2), keepdim=True)

        g = self.g_conv(struct_y).view(b, self.d_k, n)            # [B, d_k, N]
        aff = torch.bmm(g.transpose(1, 2), g) * self.scale        # [B, N, N]
        aff = aff - aff.mean(dim=(1, 2), keepdim=True)

        sasa = torch.sigmoid(att) * torch.sigmoid(aff)
        sasa = sasa / (sasa.sum(dim=-1, keepdim=True) + 1e-6)

        v = self.v_conv(x).view(b, c, n)                          # [B, C, N]
        out = torch.bmm(v, sasa.transpose(1, 2)).view(b, c, h, w)
        return x + self.gamma * out


def build_gaussian_dw_conv(kernel_size: int = 9, sigma: float = 2.5) -> nn.Conv2d:
    """Frozen analytic 2-channel depthwise Gaussian smoother for C² flow continuity."""
    half = kernel_size // 2
    r2 = torch.arange(-half, half + 1, dtype=torch.float64).square()
    g = torch.exp(-(r2[:, None] + r2[None, :]) / (2.0 * sigma * sigma))
    g = (g / g.sum()).float()
    layer = nn.Conv2d(2, 2, kernel_size, padding=half, groups=2, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[0, 0].copy_(g)
        layer.weight[1, 0].copy_(g)
    layer.requires_grad_(False)
    return layer


class ContourFlowUNet(nn.Module):
    """Non-collapsing CoordConv Pre-Act ResUNet for smooth contour optical flow."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c1, c2, c3, c4, c5 = self.cfg.base_channels

        # Fixed [-1, 1] (x, y) coordinate grids for 512x512 stem and 16x16 bottleneck
        y512, x512 = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 512), torch.linspace(-1.0, 1.0, 512), indexing="ij"
        )
        self.register_buffer("coord_512", torch.stack([x512, y512], dim=0).unsqueeze(0), persistent=False)
        y16, x16 = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 16), torch.linspace(-1.0, 1.0, 16), indexing="ij"
        )
        self.register_buffer("coord_16", torch.stack([x16, y16], dim=0).unsqueeze(0), persistent=False)

        self.down = nn.AvgPool2d(2, count_include_pad=False)
        self.act = nn.LeakyReLU(0.1, inplace=False)

        # Stem: 512 (6ch) -> 256 (c1) -> 128 (c2)
        self.stem = nn.Sequential(
            nn.Conv2d(6, c1, 3, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=False),
            PreActResBlock(c1, c1),
        )
        self.enc2 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=True), PreActResBlock(c2, c2))
        self.enc3 = nn.Sequential(nn.AvgPool2d(2, count_include_pad=False), PreActResBlock(c2, c3))
        self.enc4 = nn.Sequential(nn.AvgPool2d(2, count_include_pad=False), PreActResBlock(c3, c4))
        self.enc5 = nn.Sequential(nn.AvgPool2d(2, count_include_pad=False), PreActResBlock(c4, c5))

        # Bottleneck at 16x16 with CoordConv + Multi-Scale Dilated Context + CBAM (+ optional LiteSASA)
        self.bot_proj = nn.Conv2d(c5 + 2, c5, 1, bias=True)
        self.bot_d1 = PreActResBlock(c5, c5, dilation=1)
        self.bot_d2 = PreActResBlock(c5, c5, dilation=2)
        self.bot_d4 = PreActResBlock(c5, c5, dilation=4)
        self.bot_cbam = LiteCBAM(c5, 16)
        self.bot_sasa = LiteSASA(c5, struct_channels=4) if self.cfg.use_sasa else None

        # Decoder: 16 -> 32 -> 64 -> 128
        self.up4 = nn.Conv2d(c5, c4, 1, bias=True)
        self.dec4 = PreActResBlock(c4 + c4, c4)
        self.att4 = LiteCBAM(c4, 32)

        self.up3 = nn.Conv2d(c4, c3, 1, bias=True)
        self.dec3 = PreActResBlock(c3 + c3, c3)
        self.att3 = LiteCBAM(c3, 64)

        self.up2 = nn.Conv2d(c3, c2, 1, bias=True)
        self.dec2 = PreActResBlock(c2 + c2, c2)

        # Continuous zero-centered displacement head at 128x128 (no negative-biased hard gate!)
        self.head = nn.Sequential(
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(c2, c2 // 2, 3, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=False),
            nn.Conv2d(c2 // 2, 2, 3, padding=1, bias=True),
        )
        # Initialize final head with std=0.02 so initial backbone gradients stay strong
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, mean=0.0, std=0.02)

        self.smooth = build_gaussian_dw_conv(self.cfg.smooth_kernel_128, self.cfg.smooth_sigma_128)

    def _soft_support_128(self, mask_512: torch.Tensor) -> torch.Tensor:
        """Build tight smooth [0, 1] support envelope on 128x128 directly from input contour mask.

        Guarantees exact 0.0 when mask==0 and sufficient outward halo for sunken temple fills.
        """
        m128 = F.avg_pool2d(mask_512, 4, count_include_pad=False)
        k = int(self.cfg.support_dilate_k)
        dil = F.max_pool2d(m128, kernel_size=k, stride=1, padding=k // 2)
        return torch.clamp(dil * 3.0, 0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        coord512 = self.coord_512 if b == 1 else self.coord_512.expand(b, -1, -1, -1)
        x_in = torch.cat([x, coord512], dim=1)  # [B, 6, 512, 512]

        s1 = self.stem(x_in)      # [B, c1, 256, 256]
        s2 = self.enc2(s1)        # [B, c2, 128, 128]
        s3 = self.enc3(s2)        # [B, c3, 64, 64]
        s4 = self.enc4(s3)        # [B, c4, 32, 32]
        s5 = self.enc5(s4)        # [B, c5, 16, 16]

        coord16 = self.coord_16 if b == 1 else self.coord_16.expand(b, -1, -1, -1)
        b_in = self.bot_proj(torch.cat([s5, coord16], dim=1))
        b_feat = self.bot_cbam(self.bot_d4(self.bot_d2(self.bot_d1(b_in))))
        if self.bot_sasa is not None:
            m16 = F.avg_pool2d(x[:, 3:4], 32, count_include_pad=False)
            m16_halo = F.max_pool2d(m16, kernel_size=3, stride=1, padding=1) - m16
            struct_y = torch.cat([m16, m16_halo, coord16], dim=1)
            b_feat = self.bot_sasa(b_feat, struct_y)

        d4 = F.interpolate(self.up4(b_feat), scale_factor=2, mode="bilinear", align_corners=True)
        d4 = self.att4(self.dec4(torch.cat([d4, s4], dim=1)))

        d3 = F.interpolate(self.up3(d4), scale_factor=2, mode="bilinear", align_corners=True)
        d3 = self.att3(self.dec3(torch.cat([d3, s3], dim=1)))

        d2 = F.interpolate(self.up2(d3), scale_factor=2, mode="bilinear", align_corners=True)
        d2 = self.dec2(torch.cat([d2, s2], dim=1))

        flow_128 = self.cfg.max_disp_norm * torch.tanh(self.head(d2))
        support_128 = self._soft_support_128(x[:, 3:4])
        flow_128 = self.smooth(flow_128 * support_128) * support_128

        return F.interpolate(flow_128, scale_factor=4, mode="bilinear", align_corners=True)
