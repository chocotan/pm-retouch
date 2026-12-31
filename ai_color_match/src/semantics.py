#!/usr/bin/env python3
"""Forkserver-safe Semantic Mask Extractor & Physiological Skin-Hue Guardrail (standalone Pure-Lightroom pipeline)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch

from .arch import oklab_to_srgb_torch, srgb_to_oklab_torch


def _softmax_np(x: np.ndarray, axis: int = 0) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-12)


@torch.no_grad()
def apply_skin_hue_guardrail(
    source_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    skin_mask: torch.Tensor,
) -> torch.Tensor:
    """Shield portrait skin from pathological green/purple spills or upward bleaching in Oklab."""
    src_ok = srgb_to_oklab_torch(source_rgb)
    tgt_ok = srgb_to_oklab_torch(target_rgb)

    s_l, s_a, s_b = src_ok[:, 0:1], src_ok[:, 1:2], src_ok[:, 2:3]
    t_l, t_a, t_b = tgt_ok[:, 0:1], tgt_ok[:, 1:2], tgt_ok[:, 2:3]

    chroma_t = torch.sqrt(t_a * t_a + t_b * t_b + 1e-8)
    chroma_s = torch.sqrt(s_a * s_a + s_b * s_b + 1e-8)
    near_grey = ((chroma_t - 0.015) / 0.025).clamp(0.0, 1.0)
    angle_t = torch.atan2(t_b, t_a)
    angle_s = torch.atan2(s_b, s_a)
    angle_clamped = angle_t.clamp(0.22, 1.02) * near_grey + angle_s.clamp(0.22, 1.02) * (1.0 - near_grey)

    chroma_lo = torch.minimum(chroma_s * 0.65, torch.full_like(chroma_s, 0.032))
    chroma_hi = chroma_s * 1.35 + 0.025
    chroma_safe = chroma_t.clamp(min=chroma_lo, max=chroma_hi)
    safe_a = chroma_safe * torch.cos(angle_clamped)
    safe_b = chroma_safe * torch.sin(angle_clamped)

    skin_w = (skin_mask * 0.72).clamp(0.0, 0.85)
    t_l_guarded = torch.minimum(t_l, s_l + 0.035)
    out_l = s_l * (0.12 * skin_w) + t_l_guarded * (1.0 - 0.12 * skin_w)
    out_a = safe_a * skin_w + t_a * (1.0 - skin_w)
    out_b = safe_b * skin_w + t_b * (1.0 - skin_w)
    return oklab_to_srgb_torch(torch.cat([out_l, out_a, out_b], dim=1))


class SemanticMaskExtractor:
    """Forkserver-safe 4-class `[skin, person_hair, sky_water, foliage_bg]` semantic extractor."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        threads: int = 2,
        *,
        scene_seg_onnx: Path | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.threads = int(threads)
        self.scene_seg_onnx = Path(scene_seg_onnx) if scene_seg_onnx else None
        self._scene_seg: ort.InferenceSession | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {"cache_dir": self.cache_dir, "threads": self.threads, "scene_seg_onnx": self.scene_seg_onnx}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._scene_seg = None

    def _ensure_session(self) -> None:
        if self._scene_seg is not None or not (self.scene_seg_onnx and self.scene_seg_onnx.is_file()):
            return
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, self.threads)
        opts.inter_op_num_threads = 1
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

        self._ensure_session()
        if self._scene_seg is None:
            skin_256, sem4_16 = self._extract_heuristic(rgb_u8)
        else:
            h, w = rgb_u8.shape[:2]
            scale = min(512.0 / w, 512.0 / h)
            nw, nh = max(1, min(512, int(round(w * scale)))), max(1, min(512, int(round(h * scale))))
            ox, oy = (512 - nw) // 2, (512 - nh) // 2
            canvas = np.full((512, 512, 3), (124, 116, 104), dtype=np.uint8)
            canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x = ((canvas.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None]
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
            if not cp.is_file():
                cp.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = cp.with_name(f".{cp.name}.tmp.npz")
                np.savez(tmp_p, skin=np.clip(np.rint(skin_256 * 255.0), 0, 255).astype(np.uint8), sem4=sem4_16)
                tmp_p.replace(cp)
        return skin_256, sem4_16
