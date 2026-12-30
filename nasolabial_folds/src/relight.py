"""Analytic linear-sRGB irradiance relighting synthesis on 256x256 portrait ROIs."""
from __future__ import annotations

import numpy as np


SYNTHESIS_VERSION = "PM-Fold/relight-1"
LEVELS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)


def _generator(seed, stream):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("expected nonnegative integer seeds")
    sequence = np.random.SeedSequence(int(seed), spawn_key=(stream,))
    return np.random.Generator(np.random.PCG64(sequence))


def _check_roi(rgb, masks, anchors, clean, levels):
    if (rgb.shape != (256, 256, 3) or rgb.dtype != np.float32 or
            not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 255):
        raise ValueError("expected finite [256,256,3] sRGB float32 RGB in [0,255]")
    for name, mask in masks.items():
        if mask.shape != (2, 256, 256) or mask.dtype != np.bool_:
            raise ValueError(f"{name}: expected bool[2,256,256]")
    counts = sum(masks[k].sum(0, dtype=np.uint8) for k in ("support", "quiet", "protect", "ignore"))
    if not (counts == 1).all() or not np.array_equal(masks["editable"], masks["support"] | masks["quiet"]):
        raise ValueError("sides and native roles must partition the ROI; editable = support | quiet")
    if (masks["observable"] & ~(masks["editable"] | masks["ignore"])).any():
        raise ValueError("observable cannot cross sides or overlap protection")
    if anchors.shape != (2, 2, 2) or not np.isfinite(anchors).all():
        raise ValueError("expected finite anchors_xy[side,nose-to-mouth,xy]")
    if clean.shape != (2,) or clean.dtype != np.bool_ or (clean & masks["support"].any((1, 2))).any():
        raise ValueError("clean must be bool[2]; native support precludes clean")
    if levels.shape != (2,) or not ((levels >= 0) & (levels <= 1)).all():
        raise ValueError("expected two finite levels in [0,1]")


def _light(view_seed, heldout, light_xyz, fill):
    rng = _generator(view_seed, 0)
    if light_xyz is not None or fill is not None:
        if not heldout or light_xyz is None or fill is None:
            raise ValueError("explicit direction and fill are paired probe-only arguments")
        v = np.asarray(light_xyz, dtype=np.float64)
        if v.shape != (3,) or not np.isfinite(v).all() or not 0 < np.abs(v).max() <= 1e6:
            raise ValueError("invalid light vector")
        v = v / np.abs(v).max()
        v /= np.linalg.norm(v)
        if v[2] < 0.5 or not 0.25 <= fill <= 1.0:
            raise ValueError("probe requires camera-facing key z >= 0.5 and fill in [0.25,1]")
        return v, float(fill)
    if heldout:
        x, y = rng.choice([-1.0, 1.0]) * rng.uniform(0.78, 0.84), rng.uniform(0.0, 0.18)
    else:
        x, y = rng.uniform(-0.70, 0.70), rng.uniform(0.0, 0.45)
    return np.array([x, y, np.sqrt(1 - x * x - y * y)]), float(rng.uniform(0.30, 0.75))


def _surface(points, side, view_seed, heldout):
    rng = _generator(view_seed, 1 + side)
    start, end = points.astype(np.float64)
    length = np.linalg.norm(end - start)
    ux, uy = (end - start) / length
    y, x = np.ogrid[:256, :256]
    along = ((x - start[0]) * ux + (y - start[1]) * uy) / length
    across = (2 * side - 1) * ((x - start[0]) * uy - (y - start[1]) * ux)
    t = np.clip(along, 0.0, 1.0)
    bow = length * rng.uniform(0.04, 0.16)
    width = max(1.0, length * rng.uniform(0.028, 0.065))
    if heldout:
        bend = np.sin(np.pi * t) + 0.40 * np.sin(2 * np.pi * t)
    else:
        bend = 4 * t * (1 - t) * (1 + rng.uniform(-0.4, 0.4) * (2 * t - 1))
    u = (across - bow * bend) / (width * (1.18 - 0.38 * t))
    band = (along > 0) & (along < 1) & (np.abs(u) < 4.0)
    edge = np.clip(4 - np.abs(u), 0.0, 1.0)
    envelope = (4 * t * (1 - t)) ** 2 * (1.25 - 0.55 * t) * edge ** 2 * (3 - 2 * edge)
    if rng.random() < 0.45:
        gap = (t - rng.uniform(0.25, 0.80)) / rng.uniform(0.05, 0.13)
        envelope *= 1 - rng.uniform(0.65, 1.0) * np.exp(-0.5 * gap ** 2)

    def bell(d):
        return np.maximum(0.0, 1 - d * d / 9) ** 4 if heldout else np.exp(-0.5 * d * d)

    shoulder = rng.uniform(0.12, 0.32) * bell((u - 2.0) / 1.1)
    height = width * rng.uniform(0.28, 0.65) * envelope * (shoulder - bell(u))
    dy, dx = np.gradient(height)
    shallow = rng.uniform(0.15, 0.45)
    return band, along, u, dx, dy, shallow


def _contrast(dx, dy, shallow, light, fill):
    lateral = -dx * light[0] + dy * light[1]
    slope2 = dx * dx + dy * dy

    def irradiance(depth):
        cosine = (light[2] + depth * lateral) / np.sqrt(1 + depth * depth * slope2)
        return fill + (1 - fill) * np.maximum(0.0, cosine)

    return irradiance(1.0) / irradiance(shallow) - 1.0


def _shade(rgb, contrast):
    shaded = rgb.copy()
    active = contrast != 0
    c = rgb[active].astype(np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    linear *= 1 + contrast[active, None]
    encoded = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    shaded[active] = 255 * encoded
    return shaded


def _dilate(mask, radius):
    out = mask
    for axis in (0, 1):
        padded = np.pad(out, ((radius, radius), (0, 0)) if axis == 0 else ((0, 0), (radius, radius)))
        out = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=axis).any(-1)
    return out


def _feather(editable):
    one = ~_dilate(~editable, 1)
    two = ~_dilate(~editable, 2)
    return (editable.astype(np.float32) + one + two) / 3.0


def _augmentation(aug_seed, augment):
    rng = _generator(aug_seed, 3)
    flip = bool(augment and rng.random() < 0.5)
    exposure = rng.uniform(0.82, 1.04) if augment else 1.0
    warmth = rng.uniform(-0.025, 0.025) if augment else 0.0
    gain = np.float32([1 + warmth, 1.0, 1 - warmth]) * exposure
    blur = rng.uniform(0.0, 0.35) if augment else 0.0
    return flip, gain, blur


def _display(rgb, gain, blur):
    if blur:
        p = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="reflect")
        a = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) * 0.25
        soft = (a[:-2] + 2 * a[1:-1] + a[2:]) * 0.25
        rgb = rgb + blur * (soft - rgb)
    return np.rint((rgb * gain).clip(0.0, 255.0))


def _saturated(rgb):
    return ((rgb <= 0.0) | (rgb >= 255.0)).any(-1)


def synthesize(rgb, *, anchors_xy, editable, support, protect, quiet, ignore,
               view_seed: int, aug_seed: int, levels, clean=(False, False),
               heldout: bool = False, augment: bool = True, observable=None,
               light_xyz=None, fill=None) -> dict:
    """Apply analytic linear-irradiance contrast synthesis matching PM-Fold/1 masks."""
    if type(heldout) is not bool or type(augment) is not bool:
        raise ValueError("expected boolean heldout and augment")
    masks = dict(editable=editable, support=support, protect=protect, quiet=quiet, ignore=ignore,
                 observable=editable if observable is None else observable)
    anchors = np.asarray(anchors_xy, dtype=np.float32)
    levels = np.asarray(levels, dtype=np.float32)
    clean = np.asarray(clean)
    _check_roi(rgb, masks, anchors, clean, levels)
    light, fill = _light(view_seed, heldout, light_xyz, fill)
    flip, gain, blur = _augmentation(aug_seed, augment)
    base_q = _display(rgb, gain, blur)
    base = base_q if augment else rgb.copy()
    native_clip = _saturated(rgb)
    display_clip = _saturated(base_q)
    masks["observable"] = masks["observable"] & ~(native_clip | display_clip)
    injected = base.copy()
    for key in ("valid", "clipped", "lost", "ring", "occluded"):
        masks[key] = np.zeros_like(editable)
    status = []
    for i, (points, level) in enumerate(zip(anchors, levels)):
        if level == 0:
            status.append("zero_level")
            continue
        if (points < 0).any() or (points > 255).any() or points[1, 1] - points[0, 1] < 4:
            status.append("unusable_geometry")
            continue
        band, _, _, dx, dy, shallow = _surface(points, i, view_seed, heldout)
        masks["occluded"][i] = band & ~editable[i]
        requested = band & editable[i]
        if not requested.any():
            status.append("no_visible_skin")
            continue
        change = _contrast(dx, dy, shallow, light, fill)
        change *= level * _feather(editable[i]) * band
        shaded = _shade(rgb, change)
        tainted = native_clip | _saturated(shaded)
        if blur:
            tainted = _dilate(tainted, 1)
        trial = _display(shaded.clip(0.0, 255.0), gain, blur)
        clipped = requested & (tainted | display_clip | _saturated(trial))
        changed = (trial != base_q).any(-1)
        valid = requested & ~clipped & changed
        masks["valid"][i] = valid
        masks["clipped"][i] = clipped
        masks["lost"][i] = requested & ~clipped & ~changed
        if not valid.any():
            status.append("saturated" if clipped[requested].all() else "unmeasurable")
            continue
        injected[valid] = base[valid] + (trial[valid] - base_q[valid])
        masks["ring"][i] = _dilate(requested, 4) & quiet[i] & ~requested
        status.append("measurable")

    if flip:
        base, injected = base[:, ::-1].copy(), injected[:, ::-1].copy()
        masks = {k: m[::-1, :, ::-1].copy() for k, m in masks.items()}
        levels, clean = levels[::-1].copy(), clean[::-1].copy()
        anchors = anchors[::-1].copy()
        anchors[..., 0] = 255 - anchors[..., 0]
        light[0] *= -1
        status.reverse()
    delta = injected - base
    stats = {key: masks[key].sum((1, 2)).tolist()
             for key in ("valid", "clipped", "lost", "occluded", "ring")}
    stats.update(version=SYNTHESIS_VERSION, heldout=heldout, status=status, augment=augment,
                 view_seed=int(view_seed), aug_seed=int(aug_seed), light_xyz=light.tolist(),
                 fill=fill, gain=gain.tolist(), blur=blur,
                 weak=(masks["valid"] & (np.abs(delta).max(-1) < 3.0)).sum((1, 2)).tolist(),
                 small=[0 < n < 40 for n in stats["valid"]])
    return dict(base=base, injected=injected, delta=delta, anchors_xy=anchors, levels=levels,
                flipped=flip, clean=clean, stats=stats, **masks)
