"""Core model architecture, hybrid teacher, dataset, losses, and trainer for AI Color Match."""

from .arch import (
    INPUT_HW,
    LUT_SIZE,
    GRID_D,
    GRID_H,
    GRID_W,
    SCHEMA_VERSION,
    SpatialColorMatchConfig,
    SpatialColorMatchNet,
    apply_color_match_controls,
    export_ai_color_match_onnx,
    render_spatial_color_match,
    srgb_to_oklab_torch,
)
from .losses import SKIN_RGB_01, SpatialColorMatchLoss

__all__ = [
    "INPUT_HW",
    "LUT_SIZE",
    "GRID_D",
    "GRID_H",
    "GRID_W",
    "SCHEMA_VERSION",
    "SKIN_RGB_01",
    "SpatialColorMatchConfig",
    "SpatialColorMatchLoss",
    "SpatialColorMatchNet",
    "apply_color_match_controls",
    "export_ai_color_match_onnx",
    "render_spatial_color_match",
    "srgb_to_oklab_torch",
]
