#!/usr/bin/env python3
"""Standalone ONNX inference CLI for PM-Fold/Base/2 on a portrait image.

Supports:
  - Zero manual landmarks (auto-runs MediaPipe 478-pt detector when `--landmarks` is omitted)
  - LaPa-106 `.txt` landmarks (+ optional 11-class `.png` label mask)
  - MediaPipe 468/478-pt `.json` / `.npy` landmarks
  - Custom 194-pt `.json` / `.npy` landmarks

Outputs `retouched_roi.png`, `compare.jpg`, and feathered full-resolution `retouched_full.png`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

PKG_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from nasolabial_folds.src import blender_transfer, observer


def _build_inference_editable(face: observer.Face) -> np.ndarray:
    """Build clean visible-skin mask per side excluding brows/eyes/nose/lips/orbital/midline."""
    lbl_roi = cv2.warpAffine(face.labels, face.native_to_roi.astype(np.float32),
                             (256, 256), flags=cv2.INTER_NEAREST, borderValue=0)
    non_nose_org = (lbl_roi >= 2) & (lbl_roi != 6)
    non_nose_guard = cv2.dilate(non_nose_org.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    nose_core = cv2.erode(
        (lbl_roi == 6).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0
    lm_guard = non_nose_guard | nose_core
    skin_hull = (lbl_roi == 1) | ((lbl_roi == 6) & ~nose_core)
    yy, xx = np.indices((256, 256))
    nose_mid, mouth_mid = face.anchors_xy.mean(axis=0)
    mid_x = np.interp(yy, [nose_mid[1], mouth_mid[1]], [nose_mid[0], mouth_mid[0]])
    w_roi = face.native_face_width / face.native_px_per_roi_px
    orbital = np.zeros((256, 256), dtype=bool)
    for side_idx in range(2):
        eye_nat = face.landmarks_xy[(74, 83)[side_idx]]
        eye_roi = eye_nat @ face.native_to_roi[:, :2].T + face.native_to_roi[:, 2]
        orbital |= ((xx - eye_roi[0]) / (0.22 * w_roi)) ** 2 + ((yy - eye_roi[1]) / (0.16 * w_roi)) ** 2 <= 1.0
    prot = lm_guard | orbital | (~skin_hull) | (np.abs(xx - mid_x) < 2)
    return face.side_mask & (~prot)[None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', default=str(PKG_ROOT / 'nasolabial_folds/weights/pm_fold_base_2.onnx'))
    parser.add_argument('--image', required=True)
    parser.add_argument('--landmarks', default=None, help='Optional landmarks (.txt LaPa-106, .json/.npy 194-pt or 478-pt); omits for MediaPipe auto-detect')
    parser.add_argument('--task-model', default=None, help='Optional path to MediaPipe face_landmarker.task when --landmarks is omitted')
    parser.add_argument('--labels', default=None, help='Optional LaPa 11-class uint8 .png mask')
    parser.add_argument('--strength', type=float, default=1.0, help='Slider strength [0.0, 1.0]')
    parser.add_argument('--out-dir', default='./outputs')
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()

    bgr = cv2.imread(args.image, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise SystemExit(f'Failed to read image: {args.image}')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if args.landmarks is None:
        from nasolabial_folds.scripts.extract_landmarks import detect_mp478
        pts = detect_mp478(rgb, task_model=args.task_model)
        face = observer.observe_mp478(rgb, pts, face_id=Path(args.image).stem)
    else:
        lm_p = Path(args.landmarks)
        if args.labels:
            labels = cv2.imread(args.labels, cv2.IMREAD_UNCHANGED)
            pts = np.loadtxt(lm_p, skiprows=1)
            face = observer.observe_annotated(rgb, pts, labels, face_id=Path(args.image).stem)
        elif lm_p.suffix == '.txt':
            pts = np.loadtxt(lm_p, skiprows=1)
            labels = np.zeros(rgb.shape[:2], dtype=np.uint8)
            face_hull = cv2.convexHull(np.rint(pts[:33]).astype(np.int32))
            cv2.fillConvexPoly(labels, face_hull, 1)
            for cls_id, s_slice in ((2, slice(33, 42)), (3, slice(42, 51)), (4, slice(66, 74)),
                                    (5, slice(75, 83)), (6, slice(51, 66)), (7, slice(84, 104))):
                cv2.fillConvexPoly(labels, cv2.convexHull(np.rint(pts[s_slice]).astype(np.int32)), cls_id)
            face = observer.observe_annotated(rgb, pts, labels, face_id=Path(args.image).stem)
        else:
            pts = np.load(lm_p) if lm_p.suffix == '.npy' else np.asarray(json.loads(lm_p.read_text()), dtype=np.float32)
            if pts.shape[0] in (468, 478):
                face = observer.observe_mp478(rgb, pts, face_id=Path(args.image).stem)
            else:
                face = observer.observe_lm194(rgb, pts, face_id=Path(args.image).stem)

    ed = _build_inference_editable(face)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, sess_options=so, providers=['CPUExecutionProvider'])

    s_val = float(np.clip(args.strength, 0.0, 1.0))
    out_roi = sess.run(['image'], {
        'rgb': face.rgb.transpose(2, 0, 1)[None].astype(np.float32),
        'editable': ed.astype(np.float32)[None],
        'strength': np.array([[s_val, s_val]], dtype=np.float32),
    })[0][0].transpose(1, 2, 0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_u8 = np.clip(np.rint(face.rgb), 0, 255).astype(np.uint8)
    out_u8 = np.clip(np.rint(out_roi), 0, 255).astype(np.uint8)
    diff_vis = blender_transfer.signed_diff_vis(face.rgb, out_roi, gain=8.0)

    cv2.imwrite(str(out_dir / 'retouched_roi.png'), cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR))
    strip = np.hstack((orig_u8, out_u8, diff_vis))
    cv2.imwrite(str(out_dir / 'compare.jpg'), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))

    # Feather residual back into full resolution portrait
    res_roi = out_roi - face.rgb
    alpha_roi = cv2.GaussianBlur(ed.any(0).astype(np.float32), (5, 5), 1.0)
    res_full = cv2.warpAffine(res_roi, face.roi_to_native.astype(np.float32), (rgb.shape[1], rgb.shape[0]),
                              flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    alpha_full = cv2.warpAffine(alpha_roi, face.roi_to_native.astype(np.float32), (rgb.shape[1], rgb.shape[0]),
                                flags=cv2.INTER_LINEAR, borderValue=0.0)
    full_out = np.clip(np.rint(rgb.astype(np.float32) + res_full * alpha_full[..., None]), 0, 255).astype(np.uint8)
    cv2.imwrite(str(out_dir / 'retouched_full.png'), cv2.cvtColor(full_out, cv2.COLOR_RGB2BGR))
    print(json.dumps({'out_dir': str(out_dir), 'max_abs_delta_u8': round(float(np.abs(res_roi).max()), 3)}))


if __name__ == '__main__':
    main()
