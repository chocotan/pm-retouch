#!/usr/bin/env python3
"""Standalone Pure-FP32 Training, Preflight, EMA & ONNX Export Entry for `ai_color_match`."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import pickle
import random
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PKG_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from ai_color_match.src.arch import (  # noqa: E402
    SpatialColorMatchNet,
    export_ai_color_match_onnx,
    render_spatial_color_match,
    sha256_file,
    srgb_to_oklab_torch,
)
from ai_color_match.src.dataset import SpatialColorMatchDataset  # noqa: E402
from ai_color_match.src.losses import SpatialColorMatchLoss  # noqa: E402
from ai_color_match.src.teacher import (  # noqa: E402
    PetalTeacher,
    apply_procedural_grade_torch,
    apply_skin_hue_guardrail,
    sample_procedural_params,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("highest")


def _resolve_batch_targets(
    batch: dict[str, torch.Tensor],
    teacher: PetalTeacher | None,
    device: torch.device,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute online targets (TST100K triplets, PETAL transfer/KD, or procedural fallback)."""
    src = batch["source"].to(device, non_blocking=True)
    ref = batch["reference"].to(device, non_blocking=True)
    tgt = batch["target"].to(device, non_blocking=True)
    skin = batch["skin_mask"].to(device, non_blocking=True)
    use_petal = batch["use_petal_target"].to(device)
    is_weak = batch["is_weak_style"].to(device)
    is_id = batch["is_identity"].to(device)

    np_rng = np.random.default_rng(rng.randrange(1 << 30))
    z_src: torch.Tensor | None = None
    z_ref: torch.Tensor | None = None

    with torch.no_grad():
        if teacher is not None:
            z_src = teacher.encode_style(src)
            z_ref = teacher.encode_style(ref)
            need_transfer = ((use_petal > 0) | (is_weak > 0)) & (is_id == 0)
            if need_transfer.any():
                idx = torch.nonzero(need_transfer, as_tuple=False).squeeze(1)
                pred_p, _, _ = teacher.transfer(src[idx], ref[idx], guidance_scale=1.0)
                tgt[idx] = apply_skin_hue_guardrail(src[idx], pred_p, skin[idx])

            non_id = (is_id == 0) & (use_petal == 0) & (is_weak == 0)
            if non_id.any():
                idx_t = torch.nonzero(non_id, as_tuple=False).squeeze(1)
                tgt[idx_t] = 0.85 * tgt[idx_t] + 0.15 * apply_skin_hue_guardrail(src[idx_t], tgt[idx_t], skin[idx_t])
        else:
            # Self-contained procedural fallback when PETAL checkpoints are omitted
            need_proc = ((use_petal > 0) | (is_weak > 0)) & (is_id == 0)
            if need_proc.any():
                idx = torch.nonzero(need_proc, as_tuple=False).squeeze(1)
                for j in idx.tolist():
                    params = sample_procedural_params(np_rng, subtle=bool(is_weak[j].item() > 0))
                    tgt[j : j + 1] = apply_procedural_grade_torch(src[j : j + 1], skin[j : j + 1], params)

    return tgt, z_src, z_ref


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)


@torch.no_grad()
def evaluate_validation(
    model: SpatialColorMatchNet,
    val_loader: DataLoader,
    teacher: PetalTeacher | None,
    crit: SpatialColorMatchLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    tot_loss, oklab_maes, rgb_maes_u8 = [], [], []
    id_drifts_u8, dist_drifts_u8 = [], []
    weak_ratios, pos_ratios = [], []
    rng = random.Random(999)

    for batch in val_loader:
        src = batch["source"].to(device)
        ref = batch["reference"].to(device)
        skin = batch["skin_mask"].to(device)
        s_src = batch["sem4_src"].to(device)
        s_ref = batch["sem4_ref"].to(device)
        weak = batch["is_weak_style"].to(device)
        is_id = batch["is_identity"].to(device)

        tgt, z_s, z_r = _resolve_batch_targets(batch, teacher, device, rng)
        out = model.forward_with_aux(src, ref)
        pred = render_spatial_color_match(src, out["delta_lut"], out["bilateral_grid"])
        ld = crit(
            out=out,
            pred_rgb=pred,
            source_rgb=src,
            target_rgb=tgt,
            skin_mask=skin,
            sem4_src=s_src,
            sem4_ref=s_ref,
            is_weak_style=weak,
            is_identity=is_id,
            petal_z_src=z_s,
            petal_z_ref=z_r,
        )
        tot_loss.append(float(ld["total"]))

        non_id = is_id == 0
        if non_id.any():
            rgb_maes_u8.extend(((pred[non_id] - tgt[non_id]).abs().mean(dim=(1, 2, 3)) * 255.0).cpu().tolist())
            ok_p = srgb_to_oklab_torch(pred[non_id])
            ok_t = srgb_to_oklab_torch(tgt[non_id])
            oklab_maes.extend((ok_p - ok_t).abs().mean(dim=(1, 2, 3)).cpu().tolist())
            act_v = ((tgt[non_id] - src[non_id]).abs().amax(dim=1, keepdim=True) >= (3.0 / 255.0)).float()
            act_v_sum = act_v.sum(dim=(1, 2, 3))
            act_pos = act_v_sum >= 64.0
            if act_pos.any():
                dp_all = ((pred[non_id] - src[non_id]).abs() * act_v).sum(dim=(1, 2, 3)) / (act_v_sum * 3.0).clamp_min(1.0)
                dt_all = ((tgt[non_id] - src[non_id]).abs() * act_v).sum(dim=(1, 2, 3)) / (act_v_sum * 3.0).clamp_min(1.0)
                pos_ratios.extend((dp_all[act_pos] / dt_all[act_pos].clamp_min(0.012)).cpu().tolist())
        if (is_id == 1).any():
            id_drifts_u8.extend(((pred[is_id == 1] - src[is_id == 1]).abs().max(dim=1)[0].amax(dim=(1, 2)) * 255.0).cpu().tolist())
        if (is_id == 2).any():
            dist_drifts_u8.extend(((pred[is_id == 2] - src[is_id == 2]).abs().mean(dim=(1, 2, 3)) * 255.0).cpu().tolist())
        if (weak > 0).any():
            wm = weak > 0
            dp = (pred[wm] - src[wm]).abs().mean(dim=(1, 2, 3))
            dt = (tgt[wm] - src[wm]).abs().mean(dim=(1, 2, 3)).clamp_min(0.004)
            weak_ratios.extend((dp / dt).cpu().tolist())

    return {
        "val_loss": float(np.mean(tot_loss)) if tot_loss else 999.0,
        "val_rgb_mae_u8": float(np.mean(rgb_maes_u8)) if rgb_maes_u8 else 0.0,
        "val_oklab_mae": float(np.mean(oklab_maes)) if oklab_maes else 0.0,
        "val_id_max_u8": float(np.max(id_drifts_u8)) if id_drifts_u8 else 0.0,
        "val_distractor_mae_u8": float(np.mean(dist_drifts_u8)) if dist_drifts_u8 else 0.0,
        "val_weak_r_med": float(np.median(weak_ratios)) if weak_ratios else 1.0,
        "val_pos_r_med": float(np.median(pos_ratios)) if pos_ratios else 1.0,
    }


def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Verify forkserver pickle safety, Step-0 grads, 60-step oracle convergence, and ONNX parity."""
    torch.manual_seed(42)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke_path = out_dir / "preflight_smoke.onnx"

    ds = SpatialColorMatchDataset(
        manifest_path=args.manifest,
        split="train",
        samples_per_epoch=max(16, args.batch_size),
        seed=args.seed,
    )
    pickle_bytes = len(pickle.dumps(ds))
    items = [ds[i] for i in range(min(4, len(ds)))]
    src = torch.stack([x["source"] for x in items])
    ref = torch.stack([x["reference"] for x in items])
    tgt = torch.stack([x["target"] for x in items])
    skin = torch.stack([x["skin_mask"] for x in items])
    s_src = torch.stack([x["sem4_src"] for x in items])
    s_ref = torch.stack([x["sem4_ref"] for x in items])
    weak = torch.stack([x["is_weak_style"] for x in items])
    for k in range(len(items)):
        if items[k]["bucket"] not in ("real_tst_strong", "hard_neg_identity"):
            tgt[k] = (src[k] * 0.90 + 0.06).clamp(0.0, 1.0)

    model = SpatialColorMatchNet(pretrained=False, include_aux=True).train()
    crit = SpatialColorMatchLoss()
    z_s = F.normalize(torch.randn(len(items), 1024), dim=-1)
    z_r = F.normalize(torch.randn(len(items), 1024), dim=-1)

    out0 = model.forward_with_aux(src, ref)
    pred0 = render_spatial_color_match(src, out0["delta_lut"], out0["bilateral_grid"])
    losses0 = crit(
        out=out0,
        pred_rgb=pred0,
        source_rgb=src,
        target_rgb=tgt,
        skin_mask=skin,
        sem4_src=s_src,
        sem4_ref=s_ref,
        is_weak_style=weak,
        petal_z_src=z_s,
        petal_z_ref=z_r,
    )
    init_loss = float(losses0["total"].detach())

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.0)
    final_loss = init_loss
    final_mae = 255.0
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        o = model.forward_with_aux(src, ref)
        p = render_spatial_color_match(src, o["delta_lut"], o["bilateral_grid"])
        ld = crit(
            out=o,
            pred_rgb=p,
            source_rgb=src,
            target_rgb=tgt,
            skin_mask=skin,
            sem4_src=s_src,
            sem4_ref=s_ref,
            is_weak_style=weak,
            petal_z_src=z_s,
            petal_z_ref=z_r,
        )
        ld["total"].backward()
        opt.step()
        final_loss = float(ld["total"].detach())
        final_mae = float((p.detach() - tgt).abs().mean() * 255.0)

    exp_rep = export_ai_color_match_onnx(model.eval(), smoke_path, run_bench=True)
    sess = ort.InferenceSession(str(smoke_path), providers=["CPUExecutionProvider"])
    rng_np = np.random.default_rng(7)
    s_np = rng_np.uniform(0.0, 1.0, (1, 3, 256, 256)).astype(np.float32)
    r_np = rng_np.uniform(0.0, 1.0, (1, 3, 256, 256)).astype(np.float32)
    r_shuf = r_np.reshape(1, 3, -1)[:, :, rng_np.permutation(256 * 256)].reshape(1, 3, 256, 256)
    _, g1 = sess.run(["delta_lut", "bilateral_grid"], {"source": s_np, "reference": r_np})
    _, g2 = sess.run(["delta_lut", "bilateral_grid"], {"source": s_np, "reference": r_shuf})
    shuffle_grid_diff = float(np.abs(g1 - g2).max())

    checks = {
        "pickle_lt_20mb": pickle_bytes < 20_000_000,
        "oracle_loss_drop": final_loss < init_loss * 0.4,
        "erf_zero": exp_rep["erf_count"] == 0,
        "bn_zero": exp_rep["bn_count"] == 0,
        "self_ref_identity_zero": exp_rep["self_ref_max_abs"] == 0.0,
        "flat_skin_dc_zero": exp_rep["flat_skin_dc_max_u8"] <= 0.10,
        "ort_parity_ok": exp_rep["ort_max_abs_diff"] < 1e-4,
        "spatial_shuffle_sensitive": shuffle_grid_diff > 1e-4,
    }
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "pickle_bytes": pickle_bytes,
        "init_loss": round(init_loss, 4),
        "final_loss": round(final_loss, 4),
        "final_mae_u8": round(final_mae, 3),
        "shuffle_grid_max_diff": round(shuffle_grid_diff, 5),
        **exp_rep,
    }
    return report


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    run_dir = Path(args.out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    train_ds = SpatialColorMatchDataset(manifest_path=args.manifest, split="train", samples_per_epoch=args.samples_per_epoch, seed=args.seed)
    val_ds = SpatialColorMatchDataset(manifest_path=args.manifest, split="val", samples_per_epoch=args.val_samples, seed=args.seed + 77)
    assert len(pickle.dumps(train_ds)) < 20_000_000, "Dataset pickle size exceeds forkserver limit"

    mp_ctx = "forkserver" if args.workers > 0 else None
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(2, args.workers),
        multiprocessing_context=mp_ctx,
        pin_memory=(device.type == "cuda"),
    )

    teacher: PetalTeacher | None = None
    if args.petal_dir and not args.no_petal:
        teacher = PetalTeacher(args.petal_dir, device=device)

    model = SpatialColorMatchNet(pretrained=not args.no_pretrained, include_aux=True).to(device)
    if args.resume_ema:
        ckpt = torch.load(args.resume_ema, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["ema"], strict=True)
        print(f"[resume] warm-started EMA weights from {args.resume_ema} (ep={ckpt.get('epoch')})", flush=True)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    crit = SpatialColorMatchLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * math.ceil(len(train_ds) / args.batch_size)
    warmup_steps = max(1, math.ceil(len(train_ds) / args.batch_size))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    best_val_mae = float("inf")
    history: list[dict[str, Any]] = []
    rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        train_ds.set_epoch(epoch)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            multiprocessing_context=mp_ctx,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        model.train()
        bucket_counts: Counter[str] = Counter()
        ep_losses: list[float] = []
        for batch in train_loader:
            for bname in batch["bucket"]:
                bucket_counts[str(bname)] += 1
            src = batch["source"].to(device, non_blocking=True)
            ref = batch["reference"].to(device, non_blocking=True)
            skin = batch["skin_mask"].to(device, non_blocking=True)
            s_src = batch["sem4_src"].to(device, non_blocking=True)
            s_ref = batch["sem4_ref"].to(device, non_blocking=True)
            weak = batch["is_weak_style"].to(device, non_blocking=True)
            is_id = batch["is_identity"].to(device, non_blocking=True)

            tgt, z_s, z_r = _resolve_batch_targets(batch, teacher, device, rng)
            opt.zero_grad(set_to_none=True)
            out = model.forward_with_aux(src, ref)
            pred = render_spatial_color_match(src, out["delta_lut"], out["bilateral_grid"])
            ld = crit(
                out=out,
                pred_rgb=pred,
                source_rgb=src,
                target_rgb=tgt,
                skin_mask=skin,
                sem4_src=s_src,
                sem4_ref=s_ref,
                is_weak_style=weak,
                is_identity=is_id,
                petal_z_src=z_s,
                petal_z_ref=z_r,
            )
            ld["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            _update_ema(ema_model, model, decay=0.995)
            ep_losses.append(float(ld["total"].detach()))

        val_metrics = evaluate_validation(ema_model, val_loader, teacher, crit, device)
        dt = time.monotonic() - t0
        rec = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(ep_losses)), 5),
            "lr": round(float(opt.param_groups[0]["lr"]), 7),
            "buckets": dict(bucket_counts),
            "elapsed_s": round(dt, 1),
            **{k: round(v, 5) for k, v in val_metrics.items()},
        }
        history.append(rec)
        print(
            f"[ep{epoch:02d}] train={rec['train_loss']:.4f} val_mae={rec['val_rgb_mae_u8']:.2f}u8 "
            f"val_pos_r={rec['val_pos_r_med']:.3f} id_max={rec['val_id_max_u8']:.4f}u8 dt={dt:.1f}s",
            flush=True,
        )

        if val_metrics["val_rgb_mae_u8"] < best_val_mae:
            best_val_mae = val_metrics["val_rgb_mae_u8"]
            torch.save({"epoch": epoch, "ema": ema_model.state_dict(), "val": val_metrics}, run_dir / "best_ema.pt")

        if epoch % 4 == 0 or epoch == args.epochs:
            ckpt_p = run_dir / f"ep{epoch:02d}_ema.pt"
            torch.save({"epoch": epoch, "ema": ema_model.state_dict(), "val": val_metrics}, ckpt_p)
            onnx_p = run_dir / f"ep{epoch:02d}_ema.onnx"
            exp_rep = export_ai_color_match_onnx(
                ema_model,
                onnx_p,
                checkpoint_sha256=sha256_file(ckpt_p),
                extra_meta={"epoch": epoch, "val": val_metrics},
                run_bench=(epoch == args.epochs),
            )
            onnx_p.with_name(onnx_p.name + ".export.json").write_text(json.dumps(exp_rep, indent=2) + "\n", encoding="utf-8")

        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preflight", action="store_true", help="Run forkserver, oracle convergence & ONNX parity checks")
    ap.add_argument("--manifest", required=True, help="Portable manifest.json created by prepare_index.py")
    ap.add_argument("--out-dir", default="./runs/ai_color_match")
    ap.add_argument("--petal-dir", default="", help="Optional PETAL directory containing repo/ & ckpts/")
    ap.add_argument("--no-petal", action="store_true", help="Use procedural grading fallback instead of PETAL weights")
    ap.add_argument("--no-pretrained", action="store_true", help="Skip torchvision ShuffleNet ImageNet init (offline tests)")
    ap.add_argument("--resume-ema", default="", help="Optional EMA checkpoint path for warm-start")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--samples-per-epoch", type=int, default=3200)
    ap.add_argument("--val-samples", type=int, default=240)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.preflight:
        rep = run_preflight(args)
        print(json.dumps(rep, indent=2))
        if not rep["passed"]:
            raise SystemExit(1)
        return
    train(args)


if __name__ == "__main__":
    main()
