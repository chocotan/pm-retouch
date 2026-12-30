#!/usr/bin/env python3
"""Extract 478-point facial landmarks using open-source Google MediaPipe.

Saves `<image_stem>.npy` (float32, shape `(478, 2)`, pixel centers in original
image space) for portrait datasets such as FFHQ and PPR10K, ready for
`prepare_index.py --mp478-images ... --mp478-annos ...` and `infer.py`.

Requirements:
  pip install mediapipe>=0.10.14
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np


MP_TASK_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
DEFAULT_TASK_PATH = Path.home() / '.cache/pm_retouch/face_landmarker.task'
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}


class MediaPipeExtractor:
    """Wrapper supporting MediaPipe Tasks `FaceLandmarker` (478 pts) and `solutions.face_mesh`."""

    def __init__(self, *, task_model: Path | str | None = None, auto_download: bool = True,
                 min_confidence: float = 0.5):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise SystemExit(
                'mediapipe is required for automatic landmark extraction.\n'
                'Install with: pip install "mediapipe>=0.10.14"'
            ) from exc

        self._mp = mp
        self._mode = None
        self._detector = None

        model_path = Path(task_model) if task_model else DEFAULT_TASK_PATH
        if hasattr(mp, 'tasks') and hasattr(mp.tasks, 'vision') and hasattr(mp.tasks.vision, 'FaceLandmarker'):
            if not model_path.is_file():
                if auto_download:
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    print(f'[mediapipe] Downloading face_landmarker.task -> {model_path}', flush=True)
                    urlretrieve(MP_TASK_URL, model_path)
            if model_path.is_file():
                base_opts = mp.tasks.BaseOptions(model_asset_path=str(model_path))
                opts = mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=base_opts,
                    num_faces=1,
                    min_face_detection_confidence=float(min_confidence),
                    min_face_presence_confidence=float(min_confidence),
                )
                self._detector = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
                self._mode = 'tasks'
                return

        if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'face_mesh'):
            self._detector = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=float(min_confidence),
            )
            self._mode = 'solutions'
            return

        raise SystemExit(
            f'Unsupported mediapipe installation and task file missing at {model_path}. '
            f'Download {MP_TASK_URL} and pass --task-model.'
        )

    def detect(self, rgb_u8: np.ndarray) -> np.ndarray | None:
        h, w = rgb_u8.shape[:2]
        if self._mode == 'tasks':
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8))
            res = self._detector.detect(mp_img)
            if not res.face_landmarks:
                return None
            pts = res.face_landmarks[0]
            return np.array([(p.x * w - 0.5, p.y * h - 0.5) for p in pts], dtype=np.float32)

        res = self._detector.process(rgb_u8)
        if not res.multi_face_landmarks:
            return None
        pts = res.multi_face_landmarks[0].landmark
        return np.array([(p.x * w - 0.5, p.y * h - 0.5) for p in pts], dtype=np.float32)


def detect_mp478(rgb_u8: np.ndarray, *, task_model: Path | str | None = None) -> np.ndarray:
    extractor = MediaPipeExtractor(task_model=task_model, auto_download=True)
    pts = extractor.detect(rgb_u8)
    if pts is None:
        raise SystemExit('MediaPipe failed to detect a face in the input image.')
    return pts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--images-dir', required=True, help='Directory of portrait images (scanned recursively)')
    parser.add_argument('--out-dir', required=True, help='Output directory for <stem>.npy (478, 2) landmarks')
    parser.add_argument('--task-model', default=None, help='Optional path to MediaPipe face_landmarker.task')
    parser.add_argument('--no-download', action='store_true', help='Disable auto-download of face_landmarker.task')
    parser.add_argument('--min-confidence', type=float, default=0.5)
    parser.add_argument('--limit', type=int, default=0, help='Optional image limit (0 = all)')
    args = parser.parse_args()

    img_root = Path(args.images_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    extractor = MediaPipeExtractor(
        task_model=args.task_model,
        auto_download=not args.no_download,
        min_confidence=args.min_confidence,
    )

    total, ok, missed = 0, 0, 0
    for img_p in sorted(img_root.rglob('*')):
        if not img_p.is_file() or img_p.suffix.lower() not in IMG_EXTS:
            continue
        out_p = out_root / f'{img_p.stem}.npy'
        if out_p.is_file():
            ok += 1
            total += 1
            continue
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            missed += 1
            total += 1
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pts = extractor.detect(rgb)
        if pts is None or pts.shape[0] not in (468, 478) or not np.isfinite(pts).all():
            missed += 1
        else:
            np.save(out_p, pts)
            ok += 1
        total += 1
        if args.limit > 0 and total >= args.limit:
            break

    print(json.dumps({'images_dir': str(img_root), 'out_dir': str(out_root), 'total': total, 'ok': ok, 'missed': missed}))


if __name__ == '__main__':
    main()
