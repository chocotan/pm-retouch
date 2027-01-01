#!/usr/bin/env python3
"""Standalone 4K/8K teacher-free Face Fluency inference with continuous strength slider (alpha in [0, 1.5])."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from face_fluency.src.geometry import (
    align_matrix_for_lm194,
    build_contour_mask_512,
    compute_face_fg_prob_512,
    jacobian_min_and_folds,
    load_template_194,
    transform_points,
)


def _cpu_sess(path: Path, threads: int = 6) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def apply_face_fluency_fullres(
    rgb_u8: np.ndarray,
    all_lms: np.ndarray,
    model_path: Path,
    template_path: Path,
    *,
    face_parser_path: Path | None = None,
    strength: float = 1.0,
    threads: int = 6,
) -> np.ndarray:
    """Upsample predicted 512x512 backward optical flow to native HxW and remap once (zero texture loss)."""
    if not np.isfinite(strength) or strength < 0.0 or strength > 1.5:
        raise ValueError(f"strength must be finite in [0.0, 1.5], got {strength}")
    if strength == 0.0 or len(all_lms) == 0:
        return rgb_u8

    tpl194 = load_template_194(template_path)
    h, w = rgb_u8.shape[:2]
    s_flow = _cpu_sess(model_path, threads=threads)
    s_parser = _cpu_sess(face_parser_path, threads=threads) if (face_parser_path and face_parser_path.is_file()) else None

    coords_512 = np.arange(512, dtype=np.float32)
    edge_u = np.minimum(coords_512, 511.0 - coords_512)
    edge_w = np.clip(edge_u / 8.0, 0.0, 1.0)
    edge_w = edge_w * edge_w * (3.0 - 2.0 * edge_w)
    win_512 = edge_w[:, None] * edge_w[None, :]

    total_disp = np.zeros((h, w, 2), dtype=np.float32)
    lms_batch = all_lms[None] if all_lms.ndim == 2 else all_lms

    for lm194 in lms_batch:
        if lm194.shape != (194, 2) or not np.isfinite(lm194).all():
            continue
        m_512, _ = align_matrix_for_lm194(lm194, tpl194)
        lm_512 = transform_points(lm194, m_512)
        crop512 = cv2.warpAffine(rgb_u8, m_512, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if s_parser is not None:
            fg512 = compute_face_fg_prob_512(s_parser, crop512)
        else:
            fg512 = np.ones((512, 512), dtype=np.float32)
        mask512 = build_contour_mask_512(lm_512, fg512, feather_sigma=1.5)

        rgb_m11 = ((crop512.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)
        x = np.concatenate([rgb_m11, mask512[None].astype(np.float32)], axis=0)[None]
        flow = s_flow.run(None, {s_flow.get_inputs()[0].name: np.ascontiguousarray(x, dtype=np.float32)})[0][0]
        if not np.isfinite(flow).all():
            raise FloatingPointError("Non-finite flow predicted by model")

        flow_scaled = flow * win_512[None] * np.float32(strength)
        min_j, folds = jacobian_min_and_folds(flow_scaled)
        if folds > 0 or min_j < 0.15:
            safe_s = max(0.1, (1.0 - 0.25) / max(1.0 - min_j, 1e-6))
            flow_scaled *= np.float32(safe_s)

        inv_m = cv2.invertAffineTransform(m_512)
        delta_512 = flow_scaled.transpose(1, 2, 0) * np.float32(256.0)
        delta_rot = cv2.transform(delta_512, inv_m[:, :2])
        full_delta = cv2.warpAffine(
            delta_rot, inv_m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        total_disp += full_delta

    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(
        rgb_u8,
        gx + total_disp[..., 0],
        gy + total_disp[..., 1],
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=REPO_ROOT / "face_fluency/weights/face_fluency_flow_20270102.onnx")
    ap.add_argument("--template", type=Path, default=REPO_ROOT / "face_fluency/weights/face_fluency_flow.template.bin")
    ap.add_argument("--face-parser", type=Path, default=None, help="Optional 26-class face_parser.onnx for foreground masking")
    ap.add_argument("--image", type=Path, required=True, help="Input portrait image (any resolution, 4K/8K supported)")
    ap.add_argument("--landmarks-npy", type=Path, required=True, help="Path to (194, 2) or (N, 194, 2) float32 landmarks .npy")
    ap.add_argument("--strength", type=float, default=1.0, help="Continuous fluency strength alpha in [0.0, 1.5]")
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(args.image)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    lms = np.load(args.landmarks_npy).astype(np.float32)

    out_rgb = apply_face_fluency_fullres(
        rgb, lms, args.model, args.template,
        face_parser_path=args.face_parser, strength=args.strength, threads=args.threads,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.image.stem}_fluent.png"
    cv2.imwrite(str(out_path), cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR))
    print(f"Saved {out_path} ({rgb.shape[1]}x{rgb.shape[0]}, strength={args.strength})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
