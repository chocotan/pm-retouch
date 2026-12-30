"""PM-Fold/1, a random-init, FP32 lower-face ROI nasolabial fold retouching model.

Input: display-order sRGB in u8 units [0, 255]. The two editable planes are
disjoint visible skin masks (channel 0 = image-left, channel 1 = image-right).
The caller owns the ROI transform, organ protection, and slider controls.
"""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

CONTRACT_VERSION = "PM-Fold/1"
ARCH_VERSION = "PM-Fold/Base/1"
ARCH_V2_VERSION = "PM-Fold/Base/2"
TINY_VERSION = "PM-Fold/Tiny/1"
ROI_SIZE = 256
INIT_SEED = 20261229
INPUT_NAMES = ("rgb", "editable", "strength")


class FoldOutput(NamedTuple):
    image: Tensor       # N3HW delivered RGB, [0,255]
    residual: Tensor    # N3HW actual image - rgb, including gamut limiting
    confidence: Tensor  # N2HW localization, [0,1], independent of strength
    light: Tensor       # N1HW signed achromatic correction, before gamut limit
    detail: Tensor      # N3HW signed fine correction, before gamut limit


OUTPUT_NAMES = FoldOutput._fields


def _conv(cin: int, cout: int, kernel: int = 3) -> nn.Conv2d:
    # No bias anywhere in the contrast path so zero contrast stays exactly zero.
    return nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False)


class _Block(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.LeakyReLU(0.1), _conv(channels, channels),
            nn.LeakyReLU(0.1), _conv(channels, channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


def _up(x: Tensor, scale: int = 2) -> Tensor:
    return F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)


class _Context(nn.Module):
    """Wide-band shadow context alongside fine full-resolution RGB skips."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(_conv(32 + 3, 64), _Block(64))
        self.regional = nn.Sequential(nn.AvgPool2d(2), _conv(64, 96), _Block(96), _Block(96))
        self.global_light = nn.Sequential(nn.AvgPool2d(2), _conv(96, 192),
                                          _Block(192), _Block(192), _Block(192))
        self.to_region = _conv(192, 96, 1)
        self.fuse_region = _Block(96)
        self.to_local = _conv(96, 64, 1)
        self.project = _conv(64, 32)

    @staticmethod
    def _resize(x: Tensor, like: Tensor) -> Tensor:
        return F.interpolate(x, size=like.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x8: Tensor, rgb8: Tensor) -> Tensor:
        wide = (rgb8 - self._resize(F.avg_pool2d(rgb8, 4), rgb8)) / 32.0
        local = self.local(torch.cat((x8, wide), 1))
        region = self.regional(local)
        deep = self.global_light(region)
        region = self.fuse_region(region + self._resize(self.to_region(deep), region))
        return self.project(local + self._resize(self.to_local(region), local))


class FoldNet(nn.Module):
    """Shared PreAct U-Net with a full-resolution path and canonical reflected sides."""

    def __init__(self, *, variant: str = "base_v2"):
        super().__init__()
        if variant not in ("base", "base_v2", "tiny"):
            raise ValueError("expected 'base', 'base_v2', or 'tiny'")
        self._variant = variant
        self.stem = nn.Sequential(_conv(4, 8), _Block(8))
        self.down1 = nn.Sequential(nn.AvgPool2d(2), _conv(8, 16), _Block(16))
        self.down2 = nn.Sequential(nn.AvgPool2d(2), _conv(16, 24), _Block(24))
        self.down3 = nn.Sequential(nn.AvgPool2d(2), _conv(24, 32), _Block(32), _Block(32))
        self.up2 = _conv(32, 24, 1)
        self.up1 = _conv(24, 16, 1)
        self.up0 = _conv(16, 8, 1)
        self.decode2 = _Block(24)
        self.decode1 = _Block(16)
        self.decode0 = _Block(8)
        self.locator = _conv(8, 1, 1)
        self.illumination = _conv(24, 1)
        self.texture = _conv(8, 3, 1)
        self.context = _Context() if variant in ("base", "base_v2") else None

    @property
    def variant(self) -> str:
        return getattr(self, "_variant", "base" if self.context is not None else "tiny")

    @property
    def arch_version(self) -> str:
        v = self.variant
        if v == "base_v2":
            return ARCH_V2_VERSION
        return ARCH_VERSION if v == "base" else TINY_VERSION

    def _predict(self, rgb: Tensor, skin: Tensor) -> Tensor:
        rgb8 = F.avg_pool2d(rgb, 8)
        contrast = (rgb - _up(rgb8, 8)) / 16.0
        x0 = self.stem(torch.cat((contrast, skin * contrast.mean(1, keepdim=True)), 1))
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        if self.context is not None:
            x3 = x3 + self.context(x3, rgb8)
        y2 = self.decode2(x2 + _up(self.up2(x3)))
        y1 = self.decode1(x1 + _up(self.up1(y2)))
        y0 = self.decode0(x0 + _up(self.up0(y1)))
        loc = self.locator(y0).sigmoid()
        light_scale = 48.0 if self.variant == "base_v2" else 32.0
        light = _up(self.illumination(y2).tanh(), 4) * light_scale
        fine = self.texture(y0).tanh() * 3.0
        return torch.cat((loc, light, fine), 1)

    def forward(self, rgb: Tensor, editable: Tensor, strength: Tensor) -> FoldOutput:
        """FP32 tensors N3HW [0,255], N2HW binary, N2 [0,1]; H,W multiples of 8."""
        if not torch.jit.is_tracing():
            n, c, h, w = rgb.shape
            if (c != 3 or min(h, w) < 32 or h % 8 or w % 8
                    or editable.shape != (n, 2, h, w) or strength.shape != (n, 2)):
                raise ValueError("expected RGB, editable sides and strengths in PM-Fold/1 layout")
            if any(x.dtype != torch.float32 for x in (rgb, editable, strength)):
                raise TypeError("PM-Fold/1 is FP32 only")

        skin = ((editable == 1) & (editable.flip(1) == 0)).float()
        views = torch.cat((rgb, rgb.flip(3)), 0)
        masks = torch.cat((skin[:, :1], skin[:, 1:].flip(3)), 0)
        left, mirrored = self._predict(views, masks).chunk(2, 0)
        right = mirrored.flip(3)
        confidence = skin * torch.cat((left[:, :1], right[:, :1]), 1)
        if self.variant == "base_v2":
            weight = (0.15 * skin + 0.85 * confidence) * strength[:, :, None, None]
        else:
            weight = (0.5 * skin + 0.5 * confidence) * strength[:, :, None, None]
        correction = left[:, 1:] * weight[:, :1] + right[:, 1:] * weight[:, 1:]
        light, detail = correction[:, :1], correction[:, 1:]
        image = torch.where(weight.sum(1, keepdim=True) > 0,
                            (rgb + light + detail).clamp(0, 255), rgb)
        return FoldOutput(image, image - rgb, confidence, light, detail)


def initialize(seed: int = INIT_SEED, *, variant: str = "base_v2") -> FoldNet:
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return FoldNet(variant=variant).float()


def state_sha256(net: FoldNet) -> str:
    domain = CONTRACT_VERSION if net.variant == "tiny" else f"{CONTRACT_VERSION}:{net.arch_version}"
    digest = sha256(domain.encode())
    for name, value in sorted(net.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(f"\0{name}\0{array.dtype.str}\0{array.shape}\0".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def export_onnx(net: FoldNet, path: str | Path) -> None:
    import onnx

    if any(p.dtype != torch.float32 or not torch.isfinite(p).all() for p in net.parameters()):
        raise ValueError("non-FP32 or nonfinite model")
    model = deepcopy(net).to("cpu").eval()
    rgb = torch.zeros(1, 3, ROI_SIZE, ROI_SIZE, device="cpu", dtype=torch.float32)
    editable = torch.zeros_like(rgb[:, :2])
    editable[:, 0, :, :ROI_SIZE // 2] = 1
    editable[:, 1, :, ROI_SIZE // 2:] = 1
    buf = BytesIO()
    torch.onnx.export(model, (rgb, editable, rgb.new_ones((1, 2))), buf,
                      input_names=INPUT_NAMES, output_names=OUTPUT_NAMES,
                      opset_version=17, dynamo=False)
    graph = onnx.load_model_from_string(buf.getvalue())
    raw = buf.getvalue()
    if model.variant in ("base", "base_v2"):
        onnx.helper.set_model_props(graph, {
            "pm_fold.contract": CONTRACT_VERSION,
            "pm_fold.arch": model.arch_version,
            "pm_fold.state_sha256": state_sha256(model),
        })
        raw = graph.SerializeToString()
    onnx.checker.check_model(graph)
    with Path(path).open("xb") as out:
        out.write(raw)
