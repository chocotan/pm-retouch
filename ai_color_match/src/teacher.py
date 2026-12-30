#!/usr/bin/env python3
"""Hybrid Teacher (`JiacongFang/PETAL` + Oklab Skin-Hue Guardrail + Semantic Extractor)."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from .arch import srgb_to_oklab_torch

_FACE_SKIN_IDX = (1, 2, 8, 9, 17)
_FACE_PERSON_IDX = (3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21)
_FACE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_FACE_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)
_SCENE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_SCENE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_SCENE_PAD_RGB = (124, 116, 104)


def _oklab_to_linear_srgb_torch(oklab: torch.Tensor) -> torch.Tensor:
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
    return torch.cat([r, g, bv], dim=1)


def oklab_to_srgb_torch(oklab: torch.Tensor) -> torch.Tensor:
    """Convert Oklab `[B, 3, H, W]` back to display sRGB `[0, 1]`."""
    lin = _oklab_to_linear_srgb_torch(oklab).clamp(0.0, 1.0)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * torch.pow(lin.clamp_min(1e-8), 1.0 / 2.4) - 0.055).clamp(0.0, 1.0)


def apply_skin_hue_guardrail(
    source_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    skin_mask: torch.Tensor,
) -> torch.Tensor:
    """Protect portrait skin from non-physiological green/cyan/purple spills in Oklab."""
    src_ok = srgb_to_oklab_torch(source_rgb)
    tgt_ok = srgb_to_oklab_torch(target_rgb)

    s_l, s_a, s_b = src_ok[:, 0:1], src_ok[:, 1:2], src_ok[:, 2:3]
    t_l, t_a, t_b = tgt_ok[:, 0:1], tgt_ok[:, 1:2], tgt_ok[:, 2:3]

    chroma_t = torch.sqrt(t_a * t_a + t_b * t_b + 1e-8)
    chroma_s = torch.sqrt(s_a * s_a + s_b * s_b + 1e-8)
    angle_t = torch.atan2(t_b, t_a)
    angle_clamped = angle_t.clamp(0.18, 1.05)

    chroma_safe = torch.minimum(chroma_t, chroma_s * 1.35 + 0.025)
    safe_a = chroma_safe * torch.cos(angle_clamped)
    safe_b = chroma_safe * torch.sin(angle_clamped)

    skin_w = (skin_mask * 0.72).clamp(0.0, 0.85)
    out_l = s_l * (0.12 * skin_w) + t_l * (1.0 - 0.12 * skin_w)
    out_a = safe_a * skin_w + t_a * (1.0 - skin_w)
    out_b = safe_b * skin_w + t_b * (1.0 - skin_w)
    return oklab_to_srgb_torch(torch.cat([out_l, out_a, out_b], dim=1))


class PetalTeacher(nn.Module):
    """Online GPU/CPU teacher wrapping `JiacongFang/PETAL` (`style_encoder.pt` + `lut_model.pt`)."""

    def __init__(self, petal_dir: str | Path, device: str | torch.device = "cpu") -> None:
        super().__init__()
        petal_root = Path(petal_dir)
        repo_dir = petal_root / "repo" if (petal_root / "repo").is_dir() else petal_root
        ckpts_dir = petal_root / "ckpts" if (petal_root / "ckpts").is_dir() else petal_root
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        import infer as petal_infer  # type: ignore # noqa: PLC0415

        self._petal_infer = petal_infer
        self.device_obj = torch.device(device)
        sb, lut = petal_infer.load_models(
            str(ckpts_dir / "style_encoder.pt"),
            str(ckpts_dir / "lut_model.pt"),
            self.device_obj,
            torch.float32,
        )
        self.style_branch = sb.eval()
        self.lut_model = lut.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode_style(self, rgb_01: torch.Tensor) -> torch.Tensor:
        x = rgb_01.to(device=self.device_obj, dtype=torch.float32).clamp(0.0, 1.0)
        if x.shape[-2:] != (512, 512):
            x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
        lab = self._petal_infer.rgb2lab(x)
        z = self.style_branch(lab)["z"]
        return F.normalize(z, dim=-1)

    @torch.no_grad()
    def transfer(
        self,
        source_rgb: torch.Tensor,
        reference_rgb: torch.Tensor,
        *,
        guidance_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src = source_rgb.to(device=self.device_obj, dtype=torch.float32).clamp(0.0, 1.0)
        ref = reference_rgb.to(device=self.device_obj, dtype=torch.float32).clamp(0.0, 1.0)
        src_512 = F.interpolate(src, size=(512, 512), mode="bilinear", align_corners=False) if src.shape[-2:] != (512, 512) else src
        ref_512 = F.interpolate(ref, size=(512, 512), mode="bilinear", align_corners=False) if ref.shape[-2:] != (512, 512) else ref

        src_lab = self._petal_infer.rgb2lab(src)
        src_lab_512 = self._petal_infer.rgb2lab(src_512)
        ref_lab_512 = self._petal_infer.rgb2lab(ref_512)

        bsz = src.shape[0]
        z_all = self.style_branch(torch.cat([ref_lab_512, src_lab_512], dim=0))["z"]
        z_ref, z_src = z_all[:bsz], z_all[bsz:]
        z_ref = F.normalize(z_ref, dim=-1)
        z_src = F.normalize(z_src, dim=-1)

        pred_lab = self.lut_model(src_lab, z_ref, z_src, guidance_scale=guidance_scale).clamp(0.0, 1.0)
        pred_rgb = self._petal_infer.lab2rgb(pred_lab).clamp(0.0, 1.0)
        return pred_rgb, z_src, z_ref


def _softmax_np(x: np.ndarray, axis: int = 0) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-12)


class SemanticMaskExtractor:
    """Forkserver-safe 4-class `[skin, person_hair, sky_water, foliage_bg]` semantic extractor.

    Uses optional ONNX parsers (`scrfd`, `face_parser`, `scene_seg`) when provided on disk;
    otherwise uses a lightweight YCrCb/HSV color-geometry estimator with zero external dependencies.
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        threads: int = 2,
        *,
        scrfd_onnx: Path | None = None,
        face_parser_onnx: Path | None = None,
        scene_seg_onnx: Path | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.threads = int(threads)
        self.scrfd_onnx = Path(scrfd_onnx) if scrfd_onnx else None
        self.face_parser_onnx = Path(face_parser_onnx) if face_parser_onnx else None
        self.scene_seg_onnx = Path(scene_seg_onnx) if scene_seg_onnx else None
        self._face_parser: ort.InferenceSession | None = None
        self._scene_seg: ort.InferenceSession | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {
            "cache_dir": self.cache_dir,
            "threads": self.threads,
            "scrfd_onnx": self.scrfd_onnx,
            "face_parser_onnx": self.face_parser_onnx,
            "scene_seg_onnx": self.scene_seg_onnx,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._face_parser = None
        self._scene_seg = None

    def _has_onnx_parsers(self) -> bool:
        return bool(
            self.face_parser_onnx and self.face_parser_onnx.is_file()
            and self.scene_seg_onnx and self.scene_seg_onnx.is_file()
        )

    def _ensure_sessions(self) -> None:
        if self._scene_seg is not None or not self._has_onnx_parsers():
            return
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, self.threads)
        opts.inter_op_num_threads = 1
        self._face_parser = ort.InferenceSession(str(self.face_parser_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
        self._scene_seg = ort.InferenceSession(str(self.scene_seg_onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    def _extract_heuristic(self, rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rgb256 = cv2.resize(rgb_u8, (256, 256), interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(rgb256, cv2.COLOR_RGB2YCrCb)
        hsv = cv2.cvtColor(rgb256, cv2.COLOR_RGB2HSV)
        y_l, cr, cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

        skin = ((cr >= 133) & (cr <= 178) & (cb >= 77) & (cb <= 130) & (y_l >= 35)).astype(np.float32)
        skin = np.clip(cv2.GaussianBlur(skin, (7, 7), 1.5), 0.0, 1.0)
        sky_water = ((h >= 85) & (h <= 135) & (s >= 28) & (v >= 70)).astype(np.float32)
        person_other = np.clip(1.0 - skin, 0.0, 1.0) * 0.25
        foliage_bg = np.clip(1.0 - skin - sky_water - person_other, 0.0, 1.0)

        sem4 = np.stack([skin, person_other, sky_water, foliage_bg], axis=0)
        sem4 /= np.maximum(sem4.sum(axis=0, keepdims=True), 1e-4)
        sem4_16 = sem4.reshape(4, 16, 16, 16, 16).mean(axis=(2, 4)).astype(np.float32)
        return skin.astype(np.float32), sem4_16

    def extract(self, rgb_u8: np.ndarray, key_sha: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return `(skin_256 [256,256] float32, sem4_16 [4,16,16] float32)`."""
        if key_sha and self.cache_dir is not None:
            cp = self.cache_dir / key_sha[:2] / f"{key_sha}.npz"
            if cp.is_file():
                try:
                    with np.load(cp) as z:
                        return z["skin"].astype(np.float32) / 255.0, z["sem4"].astype(np.float32)
                except Exception:
                    pass

        self._ensure_sessions()
        if self._scene_seg is None:
            skin_256, sem4_16 = self._extract_heuristic(rgb_u8)
        else:
            # Optional external scene & face parser branch
            h, w = rgb_u8.shape[:2]
            scale = min(512.0 / w, 512.0 / h)
            nw, nh = max(1, min(512, int(round(w * scale)))), max(1, min(512, int(round(h * scale))))
            ox, oy = (512 - nw) // 2, (512 - nh) // 2
            canvas = np.empty((512, 512, 3), dtype=np.uint8)
            canvas[:, :] = _SCENE_PAD_RGB
            canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
            x = ((canvas.astype(np.float32) / 255.0 - _SCENE_MEAN) / _SCENE_STD).transpose(2, 0, 1)[None]
            logits = self._scene_seg.run(["logits"], {"rgb": np.ascontiguousarray(x)})[0][0]
            probs = _softmax_np(logits, axis=0)
            crop = probs[:, oy // 2 : max(1, (oy + nh) // 2), ox // 2 : max(1, (ox + nw) // 2)].transpose(1, 2, 0)
            scene_p = np.clip(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1), 0.0, 1.0)
            skin_h, _ = self._extract_heuristic(rgb_u8)
            skin_256 = np.clip(scene_p[0] * skin_h, 0.0, 1.0)
            sky_water = np.clip(scene_p[1] + scene_p[4], 0.0, 1.0)
            foliage_bg = np.clip(scene_p[[2, 3, 5, 6, 7, 8, 9, 10, 11]].sum(axis=0), 0.0, 1.0)
            person_other = np.clip(scene_p[0] - skin_256, 0.0, 1.0)
            sem4 = np.stack([skin_256, person_other, sky_water, foliage_bg], axis=0)
            sem4 /= np.maximum(sem4.sum(axis=0, keepdims=True), 1e-4)
            sem4_16 = sem4.reshape(4, 16, 16, 16, 16).mean(axis=(2, 4)).astype(np.float32)

        if key_sha and self.cache_dir is not None:
            cp = self.cache_dir / key_sha[:2] / f"{key_sha}.npz"
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_name(f".{cp.name}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
            np.savez(
                tmp,
                skin=np.clip(np.round(skin_256 * 255.0), 0, 255).astype(np.uint8),
                sem4=sem4_16.astype(np.float16),
            )
            tmp.replace(cp)

        return skin_256.astype(np.float32), sem4_16.astype(np.float32)


def sample_procedural_params(rng: np.random.Generator, subtle: bool = False) -> dict[str, Any]:
    """Sample smooth nonlinear photographic grading parameters."""
    scale = 0.45 if subtle else 1.0
    cast = rng.uniform(-0.07, 0.07, size=3).astype(np.float32) * scale
    cast -= cast.mean()
    return {
        "exposure": float(rng.uniform(-0.22, 0.22) * scale),
        "contrast": float(rng.uniform(-0.25, 0.30) * scale),
        "fade": float(rng.uniform(0.0, 0.06) * scale),
        "sat": float(rng.uniform(-0.28, 0.25) * scale),
        "cast": cast,
        "split_sh": rng.uniform(-0.10, 0.10, size=3).astype(np.float32) * scale,
        "split_hi": rng.uniform(-0.10, 0.10, size=3).astype(np.float32) * scale,
        "hue_shift_bg": float(rng.uniform(-0.12, 0.12) * scale),
    }


def apply_procedural_grade_torch(
    rgb: torch.Tensor,
    skin_mask: torch.Tensor,
    params: dict[str, Any],
) -> torch.Tensor:
    """Apply smooth nonlinear photographic grading in Oklab/sRGB with skin protection."""
    y = (0.2126 * rgb[:, 0:1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3]).clamp(0.0, 1.0)
    mid = 4.0 * y * (1.0 - y)
    c = torch.tensor(params["cast"], device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)
    sh = torch.tensor(params["split_sh"], device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)
    hi = torch.tensor(params["split_hi"], device=rgb.device, dtype=rgb.dtype).view(1, 3, 1, 1)

    graded = (
        rgb
        + params["exposure"] * mid
        + params["contrast"] * (y - 0.5) * (1.0 - 0.5 * mid)
        + c * (0.5 + 0.5 * mid)
        + sh * ((1.0 - y) ** 2)
        + hi * (y ** 2)
        + params["sat"] * (rgb - y)
        + params["fade"] * ((1.0 - y) ** 2)
    ).clamp(0.0, 1.0)

    ok = srgb_to_oklab_torch(graded)
    bg_w = (1.0 - skin_mask).clamp(0.0, 1.0)
    angle = params["hue_shift_bg"] * bg_w
    ca, sa = torch.cos(angle), torch.sin(angle)
    a_rot = ok[:, 1:2] * ca - ok[:, 2:3] * sa
    b_rot = ok[:, 1:2] * sa + ok[:, 2:3] * ca
    out = oklab_to_srgb_torch(torch.cat([ok[:, 0:1], a_rot, b_rot], dim=1))
    return apply_skin_hue_guardrail(rgb, out, skin_mask)
