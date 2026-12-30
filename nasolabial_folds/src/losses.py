"""Autonomous physics-based & contrast-preserving training losses for PM-Fold/1."""
from typing import NamedTuple

import torch
from torch import Tensor
import torch.nn.functional as F

from .arch import FoldOutput


class LossReport(NamedTuple):
    total: Tensor
    terms: dict[str, Tensor]
    counts: dict[str, Tensor]


SKIN_RGB = ((69, 46, 37), (107, 72, 55), (151, 105, 82),
            (204, 155, 127), (247, 225, 213))


def flat_fields(base: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Five constant skin-tone fields, all pixels editable, full slider strength."""
    h, w = base.shape[-2:]
    rgb = base.new_tensor(SKIN_RGB)[:, :, None, None].expand(-1, -1, h, w)
    sides = base.new_zeros((len(SKIN_RGB), 2, h, w))
    sides[:, 0, :, :w // 2] = 1
    sides[:, 1, :, w // 2:] = 1
    return rgb, sides, base.new_ones((len(SKIN_RGB), 2))


def _mean_per_side(value: Tensor, mask: Tensor) -> Tensor:
    return torch.where(mask, value, 0.0).sum((-2, -1)) / mask.sum((-2, -1)).clamp_min(1)


class _Terms:
    def __init__(self):
        self.terms: dict[str, Tensor] = {}
        self.counts: dict[str, Tensor] = {}

    def sides(self, name: str, weight: float, value: Tensor, count: Tensor) -> None:
        active = count > 0
        self.terms[name] = weight * torch.where(active, value, 0.0).sum() / active.sum().clamp_min(1)
        self.counts[name] = count.sum()

    def pixels(self, name: str, weight: float, value: Tensor, mask: Tensor) -> None:
        self.sides(name, weight, _mean_per_side(value, mask), mask.sum((-2, -1)))


def _rgb_l1(x: Tensor) -> Tensor:
    return x.abs().mean(1, keepdim=True)


def _luma(x: Tensor) -> Tensor:
    return 0.2126 * x[:, :1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]


def _valley(rgb: Tensor) -> Tensor:
    y = _luma(rgb)
    return torch.minimum(y[..., :-12], y[..., 12:]) - y[..., 6:-6]


def contrast_band(base: Tensor, support: Tensor, observable: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Fixed 13-pixel horizontal valley probe inside unclipped visible skin."""
    visible = observable & ((base > 0) & (base < 255)).all(1, keepdim=True)
    span = F.avg_pool2d(visible.float(), (1, 13), stride=1) == 1
    profile = support[..., 6:-6] & span
    k = _valley(base)
    return k, profile, profile & (k >= 0.5)


def _native(terms: _Terms, base: Tensor, out: FoldOutput, support: Tensor,
            quiet: Tensor, enabled: Tensor, gain: Tensor, observable: Tensor,
            native_weak: Tensor | None) -> None:
    terms.pixels("locate", 0.5, (1.0 - out.confidence).square(), support & enabled)
    terms.pixels("reject", 0.5, out.confidence.square(), quiet & enabled)
    r = out.residual
    silent = quiet & enabled
    terms.pixels("quiet", 1.2, F.relu(r.abs().amax(1, keepdim=True) - 0.10), silent)
    dc = torch.stack([_mean_per_side(channel, silent) for channel in r.split(1, 1)], 2)
    terms.sides("offset", 0.4, F.relu(dc.abs().amax(2) - 0.10), silent.any((-2, -1)))

    skin = support | quiet
    k, _, measurable = contrast_band(base, support, observable)
    valid = measurable & enabled
    d = k - _valley(torch.where(skin.any(1, keepdim=True), out.image, base))
    desired = k * gain
    error = F.relu(0.35 * desired - d) + F.relu(d - 0.85 * desired)
    small = support.sum((-2, -1), keepdim=True) < 40
    if native_weak is not None:
        small = small | native_weak[:, :, None, None]
    weak = valid & (small | (k < 3))
    terms.pixels("contrast", 0.5, error, valid & ~weak)
    terms.pixels("contrast_weak", 0.5, error, weak)
    relative = error / (desired.clamp_min(0) + 0.5)
    terms.pixels("contrast_ratio", 0.15, F.smooth_l1_loss(
        relative, torch.zeros_like(relative), reduction="none"), weak)

    here = skin[..., :-1, :-1]
    xpair = here & skin[..., :-1, 1:]
    ypair = here & skin[..., 1:, :-1]
    rx = _rgb_l1(r[..., :-1, 1:] - r[..., :-1, :-1])
    ry = _rgb_l1(r[..., 1:, :-1] - r[..., :-1, :-1])
    terms.pixels("texture", 0.25, (rx + ry) * 0.5, enabled & xpair & ypair)


def _injection(terms: _Terms, base_out: FoldOutput, injected_out: FoldOutput,
               delta: Tensor, valid: Tensor, clean: Tensor, gain: Tensor,
               ring: Tensor | None) -> None:
    active = valid & (gain > 0)
    clean_pixel = (valid & clean[:, :, None, None]).any(1, keepdim=True)
    observed = injected_out.residual - torch.where(clean_pixel, 0.0, base_out.residual)
    target = -delta * (gain * active).sum(1, keepdim=True)
    mag = target.abs().amax(1, keepdim=True)
    small = active.sum((-2, -1), keepdim=True) < 40
    weak = active & ((mag < 3) | small)
    error = _rgb_l1(observed - target)
    terms.pixels("restore", 1.0, error, active & ~weak)
    terms.pixels("restore_weak", 1.0, error, weak)
    dot = (observed * target).sum(1, keepdim=True)
    energy = target.square().sum(1, keepdim=True)
    ratio_error = _mean_per_side(dot - energy, weak) / (_mean_per_side(energy, weak) + 0.25)
    terms.sides("weak_ratio", 0.35, F.smooth_l1_loss(
        ratio_error, torch.zeros_like(ratio_error), reduction="none"), weak.sum((-2, -1)))
    if ring is not None:
        terms.pixels("ring", 0.15, _rgb_l1(injected_out.residual - base_out.residual),
                     ring & (gain > 0))


def common_loss(base_out: FoldOutput, *, base: Tensor, editable: Tensor, strength: Tensor,
                support: Tensor, protect: Tensor, quiet: Tensor, ignore: Tensor,
                injected_out: FoldOutput | None = None, injected: Tensor | None = None,
                delta: Tensor | None = None, valid: Tensor | None = None,
                clean: Tensor | None = None, ring: Tensor | None = None,
                observable: Tensor | None = None, native_weak: Tensor | None = None,
                flipped_out: FoldOutput | None = None, full_out: FoldOutput | None = None,
                flat_out: FoldOutput | None = None) -> LossReport:
    """Compute side-balanced physics-based autonomous loss under PM-Fold/1."""
    n, c, h, w = base.shape
    shape = (n, 2, h, w)
    if (c != 3 or w < 32 or h < 32 or strength.shape != (n, 2)
            or base.dtype != torch.float32 or strength.dtype != torch.float32):
        raise ValueError("expected FP32 RGB and two strengths per ROI")
    for mask in (editable, support, protect, quiet, ignore, valid, ring, observable):
        if mask is not None and (mask.shape != shape or mask.dtype != torch.bool):
            raise ValueError("expected bool N2HW masks")
    assignments = support.int() + quiet + protect + ignore
    if not ((assignments.sum(1) == 1).all() & (editable == (support | quiet)).all()
            & ((strength >= 0) & (strength <= 1)).all() & ((base >= 0) & (base <= 255)).all()):
        raise ValueError("ambiguous or invalid PM-Fold/1 inputs")

    if observable is None:
        observable = editable
    elif (observable & ~(editable | ignore)).any():
        raise ValueError("observable cannot cross sides or include protection")
    if native_weak is not None and (native_weak.shape != (n, 2) or native_weak.dtype != torch.bool):
        raise ValueError("expected bool N2 native grading")

    terms = _Terms()
    gain = strength[:, :, None, None]
    enabled = gain > 0
    _native(terms, base, base_out, support, quiet, enabled, gain, observable, native_weak)
    terms.pixels("protect", 1.0, _rgb_l1(base_out.residual), protect & enabled)
    terms.pixels("closed", 1.0, _rgb_l1(base_out.residual), editable & ~enabled)
    if injected_out is not None:
        if (injected is None or delta is None or valid is None or clean is None
                or clean.shape != (n, 2) or clean.dtype != torch.bool
                or injected.shape != base.shape or delta.shape != base.shape
                or injected.dtype != base.dtype or delta.dtype != base.dtype):
            raise ValueError("incomplete or misaligned injection pair")
        if not (((injected >= 0) & (injected <= 255)).all() & (delta == injected - base).all()
                & ~(clean & support.any((-2, -1))).any()
                & (valid.any(1, keepdim=True) == (delta.abs().amax(1, keepdim=True) > 0)).all()
                & (~valid | editable).all()):
            raise ValueError("invalid injection support or stale measured delta")
        if ring is not None and (ring & (~quiet | valid)).any():
            raise ValueError("ring must be untouched native quiet")
        _injection(terms, base_out, injected_out, delta, valid, clean, gain, ring)
    elif any(x is not None for x in (injected, delta, valid, clean, ring)):
        raise ValueError("injection labels require their paired prediction")

    if flipped_out is not None:
        error = base_out.residual - flipped_out.residual.flip(3)
        terms.pixels("flip", 0.2, F.relu(_rgb_l1(error) - 5e-5), editable & enabled)
    if full_out is not None:
        full = full_out.light + full_out.detail
        target = (base + full * (gain * editable).sum(1, keepdim=True)).clamp(0, 255)
        terms.pixels("slider", 0.2, F.relu(_rgb_l1(base_out.image - target) - 5e-5),
                     editable & enabled)
    if flat_out is not None:
        if flat_out.residual.shape != (len(SKIN_RGB), 3, h, w):
            raise ValueError("expected all five full-size flat fields")
        dc = torch.stack([half.mean((-2, -1)).abs().amax(1)
                          for half in flat_out.residual.chunk(2, dim=3)], 1)
        terms.sides("dc", 1.0, F.relu(dc - 0.10), torch.ones_like(dc, dtype=torch.long))
    return LossReport(sum(terms.terms.values()), terms.terms, terms.counts)
