#!/usr/bin/env python3
"""Full-resolution standalone ONNX inference CLI for SpatialColorMatchNet (`ai_color_match`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
import torch

PKG_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from ai_color_match.src.arch import (  # noqa: E402
    INPUT_HW,
    apply_color_match_controls,
    render_spatial_color_match,
)


def _load_srgb_upright(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(PKG_ROOT / "ai_color_match/weights/ai_color_match.onnx"))
    ap.add_argument("--source", required=True, help="Target portrait/photo to color grade")
    ap.add_argument("--reference", required=True, help="Reference photograph providing tone & color style")
    ap.add_argument("--strength", type=float, default=1.0, help="Master blend strength [0.0, 1.0]")
    ap.add_argument("--tone", type=float, default=1.0, help="Oklab lightness/tone weight [0.0, 2.0]")
    ap.add_argument("--color", type=float, default=1.0, help="Oklab chroma/hue weight [0.0, 2.0]")
    ap.add_argument("--skin-protect", type=float, default=0.65, help="Physiological skin protection [0.0, 1.0]")
    ap.add_argument("--out-dir", default="./outputs")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    src_full = _load_srgb_upright(Path(args.source))
    ref_full = _load_srgb_upright(Path(args.reference))
    h, w = src_full.shape[:2]

    src_256 = cv2.resize(src_full, (INPUT_HW[1], INPUT_HW[0]), interpolation=cv2.INTER_AREA if min(h, w) > 256 else cv2.INTER_LINEAR)
    ref_256 = cv2.resize(ref_full, (INPUT_HW[1], INPUT_HW[0]), interpolation=cv2.INTER_AREA if min(ref_full.shape[:2]) > 256 else cv2.INTER_LINEAR)

    src_in = (src_256.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    ref_in = (ref_256.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.model, sess_options=opts, providers=["CPUExecutionProvider"])
    delta_lut, bilateral_grid = sess.run(
        ["delta_lut", "bilateral_grid"],
        {"source": np.ascontiguousarray(src_in), "reference": np.ascontiguousarray(ref_in)},
    )

    src_full_t = torch.from_numpy((src_full.astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    rendered_t = render_spatial_color_match(src_full_t, torch.from_numpy(delta_lut), torch.from_numpy(bilateral_grid))
    controlled_t = apply_color_match_controls(
        src_full_t,
        rendered_t,
        strength=args.strength,
        tone=args.tone,
        color=args.color,
        skin_protect=args.skin_protect,
    )
    out_u8 = np.clip(np.rint(controlled_t[0].numpy().transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "matched.png"), cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR))

    # Build normalized-height comparison strip: Source | Reference | Output | 4x Unsigned Diff
    strip_h = min(512, h)
    def _fit_h(im_u8: np.ndarray) -> np.ndarray:
        nh = strip_h
        nw = max(1, int(round(im_u8.shape[1] * nh / im_u8.shape[0])))
        return cv2.resize(im_u8, (nw, nh), interpolation=cv2.INTER_AREA if im_u8.shape[0] > nh else cv2.INTER_LINEAR)

    diff_u8 = np.clip(np.abs(out_u8.astype(np.int16) - src_full.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
    strip = np.hstack([_fit_h(src_full), _fit_h(ref_full), _fit_h(out_u8), _fit_h(diff_u8)])
    cv2.imwrite(str(out_dir / "compare.jpg"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    mae_u8 = float(np.abs(out_u8.astype(np.float32) - src_full.astype(np.float32)).mean())
    print(json.dumps({
        "out_dir": str(out_dir),
        "resolution": [w, h],
        "mean_abs_delta_u8": round(mae_u8, 3),
        "max_abs_delta_u8": int(np.abs(out_u8.astype(np.int16) - src_full.astype(np.int16)).max()),
    }, indent=2))


if __name__ == "__main__":
    main()
