"""Render a multi-morphology 3D Blender Cycles linear-irradiance shading-ratio bank.

Run in Blender 5.3+ background mode:
  blender --background --factory-startup --disable-autoexec --offline-mode \
    -noaudio --threads 16 --python nasolabial_folds/scripts/render_blender_bank.py -- \
    --out ./data/blender_cycles_bank_v2 --num-rigs 256
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GLB = TASK_ROOT / 'assets/portrait.glb'
DEFAULT_META = TASK_ROOT / 'assets/portrait.json'
KEYS = ('FoldShallow_ScreenLeft', 'FoldShallow_ScreenRight')
ROI_SIZE = 256


def _lin_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055)
    return np.rint(np.clip(srgb * 255.0, 0.0, 255.0)).astype(np.uint8)


def _blur2d(arr: np.ndarray, passes: int = 2) -> np.ndarray:
    out = arr.astype(np.float32)
    for _ in range(passes):
        p = np.pad(out, 1, mode='edge')
        out = (
            p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]
            + 2.0 * p[1:-1, :-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:]
            + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
        ) / 16.0
    return out


def _splat_mask(points_xy: np.ndarray, radius: int, size: int = ROI_SIZE) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    xs = np.rint(points_xy[:, 0]).astype(np.int32)
    ys = np.rint(points_xy[:, 1]).astype(np.int32)
    r2 = radius * radius
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > r2:
                continue
            px = xs + dx
            py = ys + dy
            ok = (px >= 0) & (px < size) & (py >= 0) & (py < size)
            mask[py[ok], px[ok]] = True
    return mask


def _find_anchors_3d(verts: np.ndarray, support_left: list[int], support_right: list[int]) -> np.ndarray:
    anchors = np.zeros((2, 2, 3), dtype=np.float64)
    for side, idx in enumerate((support_left, support_right)):
        pts = verts[np.asarray(idx, dtype=np.int64)]
        z = pts[:, 2]
        top = z >= np.quantile(z, 0.90)
        bot = z <= np.quantile(z, 0.10)
        anchors[side, 0] = pts[top].mean(axis=0)
        anchors[side, 1] = pts[bot].mean(axis=0)
    return anchors


def _project_points(scene, cam, pts_3d: np.ndarray, size: int = ROI_SIZE) -> np.ndarray:
    out = np.zeros((len(pts_3d), 2), dtype=np.float32)
    for i, pt in enumerate(pts_3d):
        uvw = world_to_camera_view(scene, cam, Vector((float(pt[0]), float(pt[1]), float(pt[2]))))
        out[i, 0] = float(uvw.x) * size - 0.5
        out[i, 1] = (1.0 - float(uvw.y)) * size - 0.5
    return out


def _setup_scene(glb_path: Path, threads: int, samples: int):
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0
    bpy.ops.import_scene.gltf(
        filepath=str(glb_path),
        merge_vertices=False,
        import_shading='SMOOTH',
        import_scene_extras=False,
        export_import_convert_lighting_mode='SPEC',
    )
    head = bpy.data.objects['PortraitHead']
    for obj in list(scene.objects):
        if obj != head:
            bpy.data.objects.remove(obj, do_unlink=True)

    cam_data = bpy.data.cameras.new('ROI_Cam')
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = 0.145
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1.0
    cam = bpy.data.objects.new('ROI_Cam', cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    lights = {}
    for name in ('key', 'fill', 'rim'):
        ldata = bpy.data.lights.new(name, 'AREA')
        ldata.shape = 'DISK'
        ldata.normalize = True
        ldata.use_shadow = True
        lobj = bpy.data.objects.new(name, ldata)
        scene.collection.objects.link(lobj)
        lights[name] = lobj

    scene.world = None
    r = scene.render
    r.engine = 'CYCLES'
    r.threads_mode = 'FIXED'
    r.threads = threads
    r.resolution_x = ROI_SIZE
    r.resolution_y = ROI_SIZE
    r.resolution_percentage = 100
    r.pixel_aspect_x = 1
    r.pixel_aspect_y = 1
    r.film_transparent = True
    r.use_overwrite = True
    r.use_persistent_data = True
    r.use_stamp = False
    r.use_compositing = False
    r.use_sequencer = False
    r.dither_intensity = 0
    r.image_settings.file_format = 'OPEN_EXR'
    r.image_settings.color_mode = 'RGBA'
    r.image_settings.color_depth = '32'
    r.image_settings.exr_codec = 'NONE'

    cy = scene.cycles
    cy.device = 'CPU'
    cy.samples = samples
    cy.seed = 20261229
    cy.use_animated_seed = False
    cy.use_adaptive_sampling = False
    cy.use_denoising = False
    cy.pixel_filter_type = 'BOX'
    cy.max_bounces = 2
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 1
    cy.light_sampling_threshold = 0
    cy.use_light_tree = True
    return scene, head, cam, lights


def _aim(obj, target: Vector, az_deg: float, el_deg: float, dist: float) -> None:
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    direction = Vector((
        math.cos(el) * math.sin(az),
        -math.cos(el) * math.cos(az),
        math.sin(el),
    )).normalized()
    obj.location = target + direction * dist
    obj.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()


def _render_linear(scene, exr_path: Path) -> tuple[np.ndarray, np.ndarray]:
    scene.render.filepath = str(exr_path)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(exr_path))
    buf = np.empty(ROI_SIZE * ROI_SIZE * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    exr_path.unlink(missing_ok=True)
    rgba = buf.reshape(ROI_SIZE, ROI_SIZE, 4)[::-1].copy()
    return rgba[..., :3], rgba[..., 3]


def _set_fold(head, weights: tuple[float, float]) -> None:
    for name, val in zip(KEYS, weights):
        head.data.shape_keys.key_blocks[name].value = float(val)
    bpy.context.view_layer.update()


def main() -> None:
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--out', required=True)
    parser.add_argument('--glb', default=str(DEFAULT_GLB))
    parser.add_argument('--meta', default=str(DEFAULT_META))
    parser.add_argument('--num-rigs', type=int, default=256)
    parser.add_argument('--threads', type=int, default=16)
    parser.add_argument('--samples', type=int, default=24)
    parser.add_argument('--seed', type=int, default=20261229)
    args = parser.parse_args(argv)

    t_start = time.monotonic()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_in = json.loads(Path(args.meta).read_bytes())
    support_left = meta_in['support_left']
    support_right = meta_in['support_right']

    scene, head, cam, lights = _setup_scene(Path(args.glb), args.threads, args.samples)
    mat = head.data.materials[0]
    bsdf = next(n for n in mat.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')

    verts = np.array([v.co[:] for v in head.data.vertices], dtype=np.float64)
    n_verts = len(verts)
    kb_basis = head.data.shape_keys.key_blocks['Basis']
    kb_l = head.data.shape_keys.key_blocks[KEYS[0]]
    kb_r = head.data.shape_keys.key_blocks[KEYS[1]]
    basis_flat = np.empty(n_verts * 3, dtype=np.float32)
    sh_l_flat = np.empty(n_verts * 3, dtype=np.float32)
    sh_r_flat = np.empty(n_verts * 3, dtype=np.float32)
    kb_basis.data.foreach_get('co', basis_flat)
    kb_l.data.foreach_get('co', sh_l_flat)
    kb_r.data.foreach_get('co', sh_r_flat)
    disp_l = (sh_l_flat - basis_flat).reshape(n_verts, 3)
    disp_r = (sh_r_flat - basis_flat).reshape(n_verts, 3)
    shallow_pos = (basis_flat.reshape(n_verts, 3) + disp_l + disp_r).astype(np.float32)
    kb_basis.data.foreach_set('co', shallow_pos.ravel())

    z_l = verts[support_left, 2]
    t_l = np.clip((z_l.max() - verts[:, 2]) / max(float(z_l.max() - z_l.min()), 1e-6), 0.0, 1.0)
    z_r = verts[support_right, 2]
    t_r = np.clip((z_r.max() - verts[:, 2]) / max(float(z_r.max() - z_r.min()), 1e-6), 0.0, 1.0)

    def _apply_morph(morph_id: int, scale_l: float, scale_r: float) -> None:
        if morph_id == 0:
            wl, wr = np.full(n_verts, scale_l), np.full(n_verts, scale_r)
        elif morph_id == 1:
            wl = scale_l * np.where(t_l < 0.55, 0.5 * (1.0 + np.cos(np.pi * t_l / 0.55)), 0.0)
            wr = scale_r * np.where(t_r < 0.55, 0.5 * (1.0 + np.cos(np.pi * t_r / 0.55)), 0.0)
        elif morph_id == 2:
            wl, wr = np.full(n_verts, scale_l), np.full(n_verts, scale_r)
        else:
            wl = scale_l * (0.55 + 0.45 * np.cos(2.0 * np.pi * t_l))
            wr = scale_r * (0.55 + 0.45 * np.cos(2.0 * np.pi * t_r))
        deep_l = shallow_pos - (disp_l * wl[:, None]).astype(np.float32)
        deep_r = shallow_pos - (disp_r * wr[:, None]).astype(np.float32)
        kb_l.data.foreach_set('co', deep_l.ravel())
        kb_r.data.foreach_set('co', deep_r.ravel())

    anchors_3d = _find_anchors_3d(verts, support_left, support_right)
    roi_center = Vector(anchors_3d.mean(axis=(0, 1)).tolist())
    support_3d_l = verts[np.asarray(support_left, dtype=np.int64)]
    support_3d_r = verts[np.asarray(support_right, dtype=np.int64)]

    rng = np.random.Generator(np.random.PCG64(args.seed))
    n = args.num_rigs
    ratios = np.ones((n, ROI_SIZE, ROI_SIZE, 3), dtype=np.float16)
    masks = np.zeros((n, 2, ROI_SIZE, ROI_SIZE), dtype=np.uint8)
    anchors_out = np.zeros((n, 2, 2, 2), dtype=np.float32)
    previews = np.zeros((min(8, n), 2, ROI_SIZE, ROI_SIZE, 3), dtype=np.uint8)
    rigs_meta = []

    yy, xx = np.indices((ROI_SIZE, ROI_SIZE), dtype=np.float32)
    yaws = (-22.0, -14.0, -7.0, 0.0, 0.0, 7.0, 14.0, 22.0)
    pitches = (-8.0, 0.0, 0.0, 8.0)
    morph_names = ('deep_full', 'short_upper', 'broad_soft', 'mid_modulated')

    with tempfile.TemporaryDirectory() as td:
        exr_path = Path(td) / 'frame.exr'
        for i in range(n):
            morph_id = i % 4
            if i < 8:
                yaw = (0.0, 0.0, 0.0, 16.0, 0.0, -14.0, 0.0, 12.0)[i]
                pitch = (0.0, 0.0, 0.0, 4.0, -4.0, 0.0, 5.0, 0.0)[i]
                key_az = (0.0, -55.0, 55.0, -42.0, 35.0, -60.0, 48.0, -30.0)[i]
                key_el = (12.0, 15.0, 15.0, 22.0, 18.0, 10.0, 25.0, 14.0)[i]
                fill_frac = (0.45, 0.25, 0.25, 0.30, 0.35, 0.22, 0.30, 0.40)[i]
                key_size, roughness, spec, warmth, scale_j = 0.20, 0.56, 0.42, 0.0, 0.145
                s_l = (1.35, 1.15, 0.75, 1.20)[morph_id]
                s_r = (1.35, 1.15, 0.75, 0.85)[morph_id]
            else:
                yaw = float(rng.choice(yaws) + rng.uniform(-2.5, 2.5))
                pitch = float(rng.choice(pitches) + rng.uniform(-2.5, 2.5))
                key_az = float(rng.uniform(-75.0, 75.0))
                key_el = float(rng.uniform(-15.0, 55.0))
                fill_frac = float(rng.uniform(0.12, 0.85))
                key_size = float(rng.uniform(0.08, 0.55))
                roughness = float(rng.uniform(0.42, 0.78))
                spec = float(rng.uniform(0.20, 0.60))
                warmth = float(rng.uniform(-0.08, 0.08))
                scale_j = float(rng.uniform(0.136, 0.156))
                if morph_id == 0:
                    s_l = s_r = float(rng.uniform(1.00, 1.45))
                elif morph_id == 1:
                    s_l = s_r = float(rng.uniform(0.85, 1.25))
                elif morph_id == 2:
                    s_l = s_r = float(rng.uniform(0.55, 0.85))
                else:
                    s_l = float(rng.uniform(0.50, 1.30))
                    s_r = float(rng.uniform(0.50, 1.30))

            _apply_morph(morph_id, s_l, s_r)
            cam.data.ortho_scale = scale_j
            _aim(cam, roi_center, yaw, pitch, 0.45)

            bsdf.inputs['Roughness'].default_value = roughness
            bsdf.inputs['Specular IOR Level'].default_value = spec

            total_w = float(rng.uniform(3.4, 4.6)) if i >= 4 else 4.0
            key_w = total_w / (1.0 + fill_frac)
            fill_w = total_w - key_w
            key_col = (1.0 + max(0.0, warmth), 1.0, 1.0 - max(0.0, warmth)) if warmth >= 0 else (
                1.0 + warmth, 1.0, 1.0 - warmth)
            fill_col = (1.0 - 0.5 * warmth, 1.0, 1.0 + 0.5 * warmth)

            key_l = lights['key']
            key_l.data.size, key_l.data.energy, key_l.data.color = key_size, key_w, key_col
            _aim(key_l, roi_center, key_az, key_el, 0.55)

            fill_l = lights['fill']
            fill_l.data.size, fill_l.data.energy, fill_l.data.color = 0.55, fill_w, fill_col
            _aim(fill_l, roi_center, float(rng.uniform(-25.0, 25.0)) if i >= 4 else 0.0,
                 float(rng.uniform(-20.0, 15.0)) if i >= 4 else -10.0, 0.62)

            rim_l = lights['rim']
            rim_l.data.size = 0.25
            rim_l.data.energy = float(rng.uniform(0.0, 0.45)) if i >= 4 else 0.0
            rim_l.data.color = (1.0, 1.0, 1.0)
            _aim(rim_l, roi_center, float(rng.choice([-85.0, 85.0])), float(rng.uniform(10.0, 45.0)), 0.55)

            _set_fold(head, (0.0, 0.0))
            shallow_lin, alpha_s = _render_linear(scene, exr_path)
            _set_fold(head, (1.0, 1.0))
            deep_lin, alpha_d = _render_linear(scene, exr_path)

            if i < len(previews):
                previews[i, 0] = _lin_to_srgb_u8(deep_lin)
                previews[i, 1] = _lin_to_srgb_u8(shallow_lin)

            a_l = _project_points(scene, cam, anchors_3d[0])
            a_r = _project_points(scene, cam, anchors_3d[1])
            anchors_out[i, 0], anchors_out[i, 1] = a_l, a_r

            pts_l = _project_points(scene, cam, support_3d_l)
            pts_r = _project_points(scene, cam, support_3d_r)
            opaque = (alpha_s > 0.99) & (alpha_d > 0.99)

            nose_mid = 0.5 * (a_l[0] + a_r[0])
            mouth_mid = 0.5 * (a_l[1] + a_r[1])
            mid_x = np.interp(yy, [nose_mid[1], mouth_mid[1]], [nose_mid[0], mouth_mid[0]])
            own_l, own_r = xx < mid_x, xx >= mid_x

            raw_l = _splat_mask(pts_l, radius=6) & opaque & own_l
            raw_r = _splat_mask(pts_r, radius=6) & opaque & own_r
            soft = np.clip(_blur2d((raw_l | raw_r).astype(np.float32), passes=3), 0.0, 1.0)
            soft = np.where(opaque, soft, 0.0)

            raw_ratio = np.clip(deep_lin / np.maximum(shallow_lin, 1e-3), 0.45, 1.65)
            ratio = 1.0 + soft[..., None] * (raw_ratio - 1.0)
            ratios[i] = ratio.astype(np.float16)
            masks[i, 0] = (raw_l & (soft > 0.05)).astype(np.uint8)
            masks[i, 1] = (raw_r & (soft > 0.05)).astype(np.uint8)
            rigs_meta.append({'rig': i, 'morph': morph_names[morph_id], 'min_ratio': round(float(ratio.min()), 4), 'max_ratio': round(float(ratio.max()), 4)})

    np.save(out_dir / 'ratios.npy', ratios)
    np.save(out_dir / 'masks.npy', masks)
    np.save(out_dir / 'anchors.npy', anchors_out)
    np.save(out_dir / 'previews.npy', previews)
    summary = {
        'version': 'PM-Fold/blender-cycles-bank-2',
        'num_rigs': n,
        'morphs': list(morph_names),
        'roi_size': ROI_SIZE,
        'samples': args.samples,
        'threads': args.threads,
        'seed': args.seed,
        'elapsed_sec': round(time.monotonic() - t_start, 2),
        'rigs': rigs_meta,
    }
    (out_dir / 'meta.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rigs'}, sort_keys=True))


if __name__ == '__main__':
    main()
