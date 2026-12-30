"""Autonomous training CLI for PM-Fold (`PM-Fold/Base/2` & `PM-Fold/Base/1`).

Uses Blender Cycles 3D linear-irradiance shading ratios transferred onto real
high-resolution portraits alongside physics-based autonomous fold contrast,
texture preservation, quiet-skin cleanliness, and algebraic safety losses.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

PKG_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from nasolabial_folds.src import arch, losses
from nasolabial_folds.src.dataset import PortraitFoldDataset, load_manifest


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sample_weights(records: list[dict]) -> torch.DoubleTensor:
    return torch.tensor([float(r.get('weight', 1.0)) for r in records], dtype=torch.float64)


def _batch_to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def _compute_loss(net: arch.FoldNet, batch: dict, *, include_aux: bool = True):
    base = batch['base']
    injected = batch['injected']
    strength = batch['strength']
    editable = batch['editable']
    editable_f = editable.float()

    base_out = net(base, editable_f, strength)
    injected_out = net(injected, editable_f, strength)

    flipped_out = None
    full_out = None
    flat_out = None
    if include_aux:
        flipped_out = net(base.flip(3), editable_f.flip(1).flip(3), strength.flip(1))
        full_out = net(base, editable_f, torch.ones_like(strength))
        flat_rgb, flat_sides, flat_s = losses.flat_fields(base)
        flat_out = net(flat_rgb, flat_sides, flat_s)

    report = losses.common_loss(
        base_out,
        base=base,
        editable=editable,
        strength=strength,
        support=batch['support'],
        protect=batch['protect'],
        quiet=batch['quiet'],
        ignore=batch['ignore'],
        injected_out=injected_out,
        injected=injected,
        delta=batch['delta'],
        valid=batch['valid'],
        clean=batch['clean'],
        ring=batch['ring'],
        observable=batch['observable'],
        native_weak=batch['native_weak'],
        flipped_out=flipped_out,
        full_out=full_out,
        flat_out=flat_out,
    )
    return report, base_out, injected_out


def _update_ema(ema: arch.FoldNet, net: arch.FoldNet, decay: float = 0.995) -> None:
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), net.parameters()):
            pe.mul_(decay).add_(p, alpha=1.0 - decay)


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run_preflight(args) -> None:
    import onnx
    import onnxruntime as ort

    _set_seed(args.seed)
    train_rows, val_rows = load_manifest(args.manifest)
    assert train_rows, f'Empty train split in {args.manifest}'

    ds = PortraitFoldDataset(
        train_rows, bank_dir=args.bank, seed=args.seed,
        augment=True, allow_deep_fallback=True,
    )
    pickle_bytes = len(pickle.dumps(ds))
    assert pickle_bytes < 20_000_000, f'Dataset pickle too large: {pickle_bytes}'

    batch_sz = min(args.batch_size, len(train_rows))
    sampler = WeightedRandomSampler(_sample_weights(train_rows), num_samples=batch_sz, replacement=True)
    loader = DataLoader(ds, batch_size=batch_sz, sampler=sampler, num_workers=0, drop_last=True)
    batch = next(iter(loader))

    net = arch.initialize(seed=arch.INIT_SEED, variant=args.variant)
    net.train()
    with torch.no_grad():
        zm = net(batch['base'], torch.zeros_like(batch['editable'], dtype=torch.float32), batch['strength'])
        assert float(zm.residual.abs().max()) == 0.0
        zs = net(batch['base'], batch['editable'].float(), torch.zeros_like(batch['strength']))
        assert float(zs.residual.abs().max()) == 0.0
        flat_rgb, flat_sides, flat_s = losses.flat_fields(batch['base'])
        flat_out = net(flat_rgb, flat_sides, flat_s)
        dc = max(float(half.mean((-2, -1)).abs().max()) for half in flat_out.residual.chunk(2, dim=3))
        assert dc <= 0.10, f'Flat skin DC too high: {dc}'

    net.zero_grad(set_to_none=True)
    rep, _, _ = _compute_loss(net, batch, include_aux=True)
    rep.total.backward()
    grad_norms = [float(p.grad.norm()) for p in net.parameters() if p.grad is not None]
    assert grad_norms and all(np.isfinite(g) for g in grad_norms) and max(grad_norms) > 0.0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_onnx = out_dir / 'preflight_init.onnx'
    tmp_onnx.unlink(missing_ok=True)
    arch.export_onnx(net, tmp_onnx)
    m = onnx.load(str(tmp_onnx))
    ops = [n.op_type for n in m.graph.node]
    sess = ort.InferenceSession(str(tmp_onnx), providers=['CPUExecutionProvider'])
    rng = np.random.Generator(np.random.PCG64(42))
    rgb_np = rng.uniform(0, 255, (1, 3, 256, 256)).astype(np.float32)
    ed_np = np.zeros((1, 2, 256, 256), dtype=np.float32)
    ed_np[0, 0, :, :128] = 1.0
    ed_np[0, 1, :, 128:] = 1.0
    str_np = np.array([[0.75, 0.50]], dtype=np.float32)
    with torch.no_grad():
        pt_out = deepcopy(net).cpu().eval()(torch.from_numpy(rgb_np), torch.from_numpy(ed_np), torch.from_numpy(str_np))
    ort_out = sess.run(None, {'rgb': rgb_np, 'editable': ed_np, 'strength': str_np})
    max_diff = max(float(np.max(np.abs(a.numpy() - b))) for a, b in zip(pt_out, ort_out))
    tmp_onnx.unlink(missing_ok=True)
    assert max_diff < 1e-4, max_diff

    print(json.dumps({
        'status': 'PREFLIGHT_PASS',
        'arch': net.arch_version,
        'params': sum(p.numel() for p in net.parameters()),
        'train_records': len(train_rows),
        'val_records': len(val_rows),
        'dataset_pickle_bytes': pickle_bytes,
        'flat_dc_max_u8': round(dc, 6),
        'step0_loss_total': round(float(rep.total.detach()), 4),
        'step0_grad_norm_max': round(max(grad_norms), 5),
        'erf_count': ops.count('Erf'),
        'bn_count': ops.count('BatchNormalization'),
        'ort_max_abs_diff': max_diff,
    }, indent=2))


def run_train(args) -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[train] variant={args.variant} device={device} bank={args.bank}', flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows = load_manifest(args.manifest)
    assert train_rows, f'Empty train split in {args.manifest}'
    if not val_rows:
        val_rows = train_rows[:min(128, len(train_rows))]

    train_ds = PortraitFoldDataset(
        train_rows, bank_dir=args.bank, seed=args.seed,
        augment=True, allow_deep_fallback=True,
    )
    val_ds = PortraitFoldDataset(
        val_rows[:min(300, len(val_rows))], bank_dir=args.bank, seed=args.seed + 99,
        augment=False, allow_deep_fallback=False,
    )
    assert len(pickle.dumps(train_ds)) < 20_000_000

    net = arch.initialize(seed=arch.INIT_SEED, variant=args.variant).to(device)
    ema = deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)

    start_epoch = 1
    global_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        net.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        opt.load_state_dict(ckpt['opt'])
        start_epoch = int(ckpt['epoch']) + 1
        global_step = int(ckpt['global_step'])
        print(f'[train] resumed from {args.resume} at epoch={start_epoch}', flush=True)

    steps_per_epoch = args.max_steps_per_epoch if args.max_steps_per_epoch > 0 else max(1, len(train_rows) // args.batch_size)
    samples_per_epoch = steps_per_epoch * args.batch_size
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(0.5 * steps_per_epoch))

    mp_ctx = 'forkserver' if args.workers > 0 else None
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=min(2, args.workers), multiprocessing_context=mp_ctx, drop_last=False)

    weights = _sample_weights(train_rows)
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.monotonic()
        train_ds.epoch = epoch
        gen = torch.Generator().manual_seed(args.seed + epoch * 997)
        sampler = WeightedRandomSampler(weights, num_samples=samples_per_epoch, replacement=True, generator=gen)
        loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                            multiprocessing_context=mp_ctx, pin_memory=(device.type == 'cuda'), drop_last=True)

        net.train()
        running = 0.0
        for step_in_ep, batch in enumerate(loader, 1):
            global_step += 1
            if global_step <= warmup_steps:
                lr_scale = global_step / warmup_steps
            else:
                prog = (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog))
            for pg in opt.param_groups:
                pg['lr'] = args.lr * float(lr_scale)

            batch_dev = _batch_to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            rep, _, _ = _compute_loss(net, batch_dev, include_aux=(global_step % 4 == 0))
            rep.total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            _update_ema(ema, net, decay=0.995)
            running += float(rep.total.detach())

            if step_in_ep % 100 == 0 or step_in_ep == steps_per_epoch:
                print(f'ep={epoch:02d} step={step_in_ep}/{steps_per_epoch} '
                      f'loss={running/step_in_ep:.4f} lr={opt.param_groups[0]["lr"]:.2e}', flush=True)

        ema.eval()
        val_losses = []
        with torch.no_grad():
            for vbatch in val_loader:
                vrep, _, _ = _compute_loss(ema, _batch_to_device(vbatch, device), include_aux=False)
                val_losses.append(float(vrep.total))
        val_mean = float(np.mean(val_losses)) if val_losses else float('nan')
        print(f'ep={epoch:02d} done in {time.monotonic()-t0:.1f}s train_mean={running/steps_per_epoch:.4f} val_mean={val_mean:.4f}', flush=True)

        _atomic_save({
            'epoch': epoch, 'global_step': global_step, 'variant': args.variant,
            'model': net.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(),
            'val_loss': val_mean,
        }, out_dir / 'last.pt')

        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt = out_dir / f'ep{epoch:02d}_ema.pt'
            onnx_p = out_dir / f'ep{epoch:02d}_ema.onnx'
            onnx_tmp = out_dir / f'ep{epoch:02d}_ema.onnx.tmp'
            _atomic_save({'epoch': epoch, 'variant': args.variant, 'state_dict': ema.state_dict(), 'val_loss': val_mean}, ckpt)
            onnx_tmp.unlink(missing_ok=True)
            arch.export_onnx(ema, onnx_tmp)
            os.replace(onnx_tmp, onnx_p)
            print(f'saved {ckpt} and {onnx_p}', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--manifest', required=True, help='JSONL manifest produced by prepare_index.py')
    parser.add_argument('--bank', default=None, help='Blender Cycles 3D shading-ratio bank directory')
    parser.add_argument('--out-dir', default='./runs/pm_fold_base_2')
    parser.add_argument('--variant', choices=('base', 'base_v2', 'tiny'), default='base_v2')
    parser.add_argument('--resume', default=None)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-steps-per-epoch', type=int, default=800)
    parser.add_argument('--save-every', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2.5e-4)
    parser.add_argument('--seed', type=int, default=20261229)
    args = parser.parse_args()
    if args.preflight:
        run_preflight(args)
    else:
        run_train(args)


if __name__ == '__main__':
    main()
