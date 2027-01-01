"""Standalone configuration dataclasses for PM-Retouch `face_fluency`."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DataConfig:
    data_dir: Path = Path("./data")
    pool_dir: Path = Path("./data/face_fluency_pool")
    template_bin: Path = MODULE_ROOT / "weights/face_fluency_flow.template.bin"
    face_parser_onnx: Path = Path("./data/models/face_parser.onnx")
    min_short_edge: int = 512
    min_face_iod_512: float = 48.0
    max_yaw_ratio: float = 2.25
    min_yaw_ratio: float = 0.44
    max_roll_deg: float = 22.0
    seed: int = 20261230


@dataclass(frozen=True)
class WarpConfig:
    subtle_range_px: tuple[float, float] = (1.2, 2.8)
    typical_range_px: tuple[float, float] = (2.8, 5.2)
    strong_range_px: tuple[float, float] = (5.2, 6.8)
    bucket_probs: tuple[float, float, float] = (0.35, 0.45, 0.20)
    min_forward_det_j: float = 0.44
    grid_size: int = 128
    newton_iters: int = 6
    jitter_rot_deg: float = 3.5
    jitter_scale: tuple[float, float] = (0.96, 1.04)
    jitter_shift_px: float = 4.0
    prob_v3_bucket_a: float = 0.30
    prob_v3_bucket_a_weak: float = 0.25
    prob_v3_bucket_b: float = 0.25
    prob_v3_smooth_neg: float = 0.15
    prob_v3_zero_mask: float = 0.05


@dataclass(frozen=True)
class ModelConfig:
    in_channels: int = 4
    out_channels: int = 2
    base_channels: tuple[int, int, int, int, int] = (16, 32, 64, 112, 128)
    max_disp_norm: float = 0.25  # 0.25 * 256 = 64 px512 saturation ceiling
    smooth_sigma: float = 2.5
    smooth_kernel: int = 9
    use_sasa: bool = True
    support_dilate_k: int = 5
    smooth_kernel_128: int = 5
    smooth_sigma_128: float = 0.75


@dataclass(frozen=True)
class TrainConfig:
    run_id: str = "face_fluency_route_a"
    epochs: int = 12
    steps_per_epoch: int = 500
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 5e-4
    min_lr: float = 2e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ema_decay: float = 0.995
    neg_weight: float = 1.35
    num_workers: int = 6
    export_every: int = 4
    seed: int = 20261230
    runs_dir: Path = Path("./runs/face_fluency")
    exports_dir: Path = MODULE_ROOT / "weights"


from .route_a import RouteAConfig  # noqa: E402,F401
from .silhouette import SilhouetteConfig  # noqa: E402,F401
