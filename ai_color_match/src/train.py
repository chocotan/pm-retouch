#!/usr/bin/env python3
"""Standalone Pure-FP32 Training, Preflight, EMA & ONNX Export Entry for `ai_color_match` (`v5`)."""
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
from torch.utils.data import DataLoader

PKG_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from ai_color_match.src.arch import (  # noqa: E402
    INPUT_HW,
    SpatialColorMatchConfig,
    SpatialColorMatchNet,
    export_ai_color_match_onnx,
    render_spatial_color_match,
    sha256_file,
    srgb_to_oklab_torch,
)
from ai_color_match.src.dataset import SpatialColorMatchDataset  # noqa: E402
from ai_color_match.src.losses import SpatialColorMatchLoss  # noqa: E402
from ai_color_match.src.semantics import apply_skin_hue_guardrail  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("highest")


def _resolve_batch_targets(batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    """Keep real Lightroom targets 95% verbatim while shielding extreme skin casts."""
    src = batch["source"].to(device, non_blocking=True)
    tgt = batch["target"].to(device, non_blocking=True)
    skin = batch["skin_mask"].to(device, non_blocking=True)
    is_id = batch["is_identity"].to(device)
    with torch.no_grad():
        non_id = is_id == 0
        if non_id.any():
            idx = torch.nonzero(non_id, as_tuple=False).squeeze(1)
            tgt[idx] = 0.95 * tgt[idx] + 0.05 * apply_skin_hue_guardrail(src[idx], tgt[idx], skin[idx])
    return tgt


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
    crit: SpatialColorMatchLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    tot_loss, oklab_maes, rgb_maes_u8 = [], [], []
    id_drifts_u8, dist_drifts_u8, same_preset_maes_u8 = [], [], []
    pos_ratios, hue_losses, disent_losses, grid_sp_tvs, skin_dl_vals = [], [], [], [], []

    for batch in val_loader:
        src = batch["source"].to(device)
        ref = batch["reference"].to(device)
        skin = batch["skin_mask"].to(device)
        s_src = batch["sem4_src"].to(device)
        s_ref = batch["sem4_ref"].to(device)
        is_id = batch["is_identity"].to(device)
        same_preset = batch["same_preset_pair"].to(device) if "same_preset_pair" in batch else None

        tgt = _resolve_batch_targets(batch, device)
        out = model.forward_with_aux(src, ref, target_for_style=tgt)
        pred = render_spatial_color_match(src, out["delta_lut"], out["bilateral_grid"])
        ld = crit(
            out=out,
            pred_rgb=pred,
            source_rgb=src,
            target_rgb=tgt,
            skin_mask=skin,
            sem4_src=s_src,
            sem4_ref=s_ref,
            is_identity=is_id,
            same_preset_pair=same_preset,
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
                pos_ratios.extend((dp_all[act_pos] / dt_all[act_pos].clamp_min(0.004)).cpu().tolist())
            hue_losses.append(float(ld["hue"]))
            disent_losses.append(float(ld["disent"]))
            grid_sp_tvs.append(float(ld["grid_sp_tv"]))
            sk_n = skin[non_id].sum(dim=(1, 2, 3))
            has_sk = sk_n >= 64.0
            if has_sk.any():
                dL_s = ((ok_p[:, 0:1] - ok_t[:, 0:1]) * skin[non_id]).sum(dim=(1, 2, 3)) / sk_n.clamp_min(1.0)
                skin_dl_vals.extend((dL_s[has_sk] * 100.0).cpu().tolist())
        if (is_id == 1).any():
            id_drifts_u8.extend(((pred[is_id == 1] - src[is_id == 1]).abs().max(dim=1)[0].amax(dim=(1, 2)) * 255.0).cpu().tolist())
        if (is_id == 2).any():
            dist_drifts_u8.extend(((pred[is_id == 2] - src[is_id == 2]).abs().mean(dim=(1, 2, 3)) * 255.0).cpu().tolist())
        if (is_id == 3).any():
            same_preset_maes_u8.extend(((pred[is_id == 3] - src[is_id == 3]).abs().mean(dim=(1, 2, 3)) * 255.0).cpu().tolist())

    rng_sp = np.random.default_rng(20261230)
    p_src = torch.zeros((1, 3, INPUT_HW[0], INPUT_HW[1]), device=device, dtype=torch.float32)
    p_ref = torch.zeros((1, 3, INPUT_HW[0], INPUT_HW[1]), device=device, dtype=torch.float32)
    p_ref[:, :, :128, :] = torch.tensor([0.15, 0.55, 0.92], device=device).view(1, 3, 1, 1)
    p_ref[:, :, 128:, :] = torch.tensor([0.92, 0.68, 0.52], device=device).view(1, 3, 1, 1)
    p_src[:, :, :128, :] = torch.tensor([0.45, 0.48, 0.52], device=device).view(1, 3, 1, 1)
    p_src[:, :, 128:, :] = torch.tensor([0.82, 0.62, 0.48], device=device).view(1, 3, 1, 1)
    perm_t = torch.from_numpy(rng_sp.permutation(INPUT_HW[0] * INPUT_HW[1])).to(device=device)
    p_ref_shuf = p_ref.reshape(1, 3, -1)[:, :, perm_t].reshape(1, 3, INPUT_HW[0], INPUT_HW[1])
    _, g_orig = model(p_src, p_ref)
    _, g_shuf = model(p_src, p_ref_shuf)
    val_shuf_diff = float((g_orig - g_shuf).abs().max().item())

    return {
        "val_loss": float(np.mean(tot_loss)) if tot_loss else 999.0,
        "val_rgb_mae_u8": float(np.mean(rgb_maes_u8)) if rgb_maes_u8 else 0.0,
        "val_oklab_mae": float(np.mean(oklab_maes)) if oklab_maes else 0.0,
        "val_id_max_u8": float(np.max(id_drifts_u8)) if id_drifts_u8 else 0.0,
        "val_distractor_mae_u8": float(np.mean(dist_drifts_u8)) if dist_drifts_u8 else 0.0,
        "val_same_preset_mae_u8": float(np.mean(same_preset_maes_u8)) if same_preset_maes_u8 else 0.0,
        "val_pos_r_med": float(np.median(pos_ratios)) if pos_ratios else 1.0,
        "val_hue_loss": float(np.mean(hue_losses)) if hue_losses else 0.0,
        "val_disent_loss": float(np.mean(disent_losses)) if disent_losses else 0.0,
        "val_grid_sp_tv": float(np.mean(grid_sp_tvs)) if grid_sp_tvs else 0.0,
        "val_shuf_grid_diff": val_shuf_diff,
        "val_skin_dL_ok": float(np.median(skin_dl_vals)) if skin_dl_vals else 0.0,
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
    is_id = torch.stack([x["is_identity"] for x in items])
    same_p = torch.stack([x["same_preset_pair"] for x in items])

    model = SpatialColorMatchNet(SpatialColorMatchConfig(), pretrained=not args.no_pretrained).train()
    crit = SpatialColorMatchLoss()
    out0 = model.forward_with_aux(src, ref, target_for_style=tgt)
    pred0 = render_spatial_color_match(src, out0["delta_lut"], out0["bilateral_grid"])
    losses0 = crit(
        out=out0,
        pred_rgb=pred0,
        source_rgb=src,
        target_rgb=tgt,
        skin_mask=skin,
        sem4_src=s_src,
        sem4_ref=s_ref,
        is_identity=is_id,
        same_preset_pair=same_p,
    )
    init_loss = float(losses0["total"].detach())

    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.0)
    final_loss = init_loss
    final_mae = 255.0
    for _ in range(60):
        opt.zero_grad(set_to_none=True)
        o = model.forward_with_aux(src, ref, target_for_style=tgt)
        p = render_spatial_color_match(src, o["delta_lut"], o["bilateral_grid"])
        ld = crit(
            out=o,
            pred_rgb=p,
            source_rgb=src,
            target_rgb=tgt,
            skin_mask=skin,
            sem4_src=s_src,
            sem4_ref=s_ref,
            is_identity=is_id,
            same_preset_pair=same_p,
        )
        ld["total"].backward()
        opt.step()
        final_loss = float(ld["total"].detach())
        final_mae = float((p.detach() - tgt).abs().mean() * 255.0)

    exp_rep = export_ai_color_match_onnx(model.eval(), smoke_path, run_bench=True)
    sess = ort.InferenceSession(str(smoke_path), providers=["CPUExecutionProvider"])
    rng_np = np.random.default_rng(77)
    s_np = np.zeros((1, 3, INPUT_HW[0], INPUT_HW[1]), dtype=np.float32)
    r_np = np.zeros((1, 3, INPUT_HW[0], INPUT_HW[1]), dtype=np.float32)
    r_np[:, :, :128, :] = np.array([0.2, 0.5, 0.9], dtype=np.float32).reshape(1, 3, 1, 1)
    r_np[:, :, 128:, :] = np.array([0.9, 0.65, 0.5], dtype=np.float32).reshape(1, 3, 1, 1)
    s_np[:, :, :128, :] = np.array([0.5, 0.5, 0.5], dtype=np.float32).reshape(1, 3, 1, 1)
    s_np[:, :, 128:, :] = np.array([0.8, 0.6, 0.45], dtype=np.float32).reshape(1, 3, 1, 1)
    r_shuf = r_np.reshape(1, 3, -1)[:, :, rng_np.permutation(INPUT_HW[0] * INPUT_HW[1])].reshape(1, 3, INPUT_HW[0], INPUT_HW[1])
    _, g1 = sess.run(["delta_lut", "bilateral_grid"], {"source": s_np, "reference": r_np})
    _, g2 = sess.run(["delta_lut", "bilateral_grid"], {"source": s_np, "reference": r_shuf})
    shuffle_grid_diff = float(np.abs(g1 - g2).max())

    checks = {
        "pickle_lt_20mb": pickle_bytes < 20_000_000,
        "size_le_25mb": exp_rep["size_mb"] <= 25.0,
        "oracle_loss_drop": final_loss < init_loss * 0.4,
        "erf_zero": exp_rep["erf_count"] == 0,
        "bn_zero": exp_rep["bn_count"] == 0,
        "in_zero": exp_rep["in_count"] == 0,
        "gn_zero": exp_rep["gn_count"] == 0,
        "self_ref_identity_zero": exp_rep["self_ref_max_abs"] == 0.0,
        "flat_skin_dc_zero": exp_rep["flat_skin_dc_max_u8"] <= 0.10,
        "ort_parity_ok": exp_rep["ort_max_abs_diff"] < 1e-4,
        "spatial_shuffle_sensitive": shuffle_grid_diff > 1e-5,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "pickle_bytes": pickle_bytes,
        "init_loss": round(init_loss, 4),
        "final_loss": round(final_loss, 4),
        "final_mae_u8": round(final_mae, 3),
        "shuffle_grid_max_diff": round(shuffle_grid_diff, 5),
        **exp_rep,
    }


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

    cfg = SpatialColorMatchConfig()
    if args.resume_ema:
        ckpt = torch.load(args.resume_ema, map_location=device, weights_only=True)
        if isinstance(ckpt.get("arch_cfg"), dict):
            cfg = SpatialColorMatchConfig(**ckpt["arch_cfg"])
        model = SpatialColorMatchNet(cfg, pretrained=False).to(device)
        model.load_state_dict(ckpt["ema"], strict=True)
        print(f"[resume] warm-started EMA weights from {args.resume_ema} (ep={ckpt.get('epoch')})", flush=True)
    else:
        model = SpatialColorMatchNet(cfg, pretrained=not args.no_pretrained).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    crit = SpatialColorMatchLoss().to(device)
    bb_ids = {id(p) for p in model.backbone_parameters()}
    bb_params = [p for p in model.parameters() if p.requires_grad and id(p) in bb_ids]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
    assert len(bb_params) + len(head_params) == sum(1 for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.lr * args.encoder_lr_scale}, {"params": head_params, "lr": args.lr}],
        weight_decay=1e-4,
    )
    steps_per_ep = math.ceil(len(train_ds) / args.batch_size)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(1, steps_per_ep // 2) if args.resume_ema else max(1, steps_per_ep)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    best_score = float("inf")
    best_fallback_score = float("inf")
    reached_amp_gate = False
    history: list[dict[str, Any]] = []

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
            is_id = batch["is_identity"].to(device, non_blocking=True)
            same_preset = batch["same_preset_pair"].to(device, non_blocking=True) if "same_preset_pair" in batch else None

            tgt = _resolve_batch_targets(batch, device)
            opt.zero_grad(set_to_none=True)
            out = model.forward_with_aux(src, ref, target_for_style=tgt)
            pred = render_spatial_color_match(src, out["delta_lut"], out["bilateral_grid"])
            ld = crit(
                out=out,
                pred_rgb=pred,
                source_rgb=src,
                target_rgb=tgt,
                skin_mask=skin,
                sem4_src=s_src,
                sem4_ref=s_ref,
                is_identity=is_id,
                same_preset_pair=same_preset,
            )
            ld["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
            _update_ema(ema_model, model, decay=0.995)
            ep_losses.append(float(ld["total"].detach()))

        val_metrics = evaluate_validation(ema_model, val_loader, crit, device)
        val_select_score = (
            val_metrics["val_rgb_mae_u8"]
            + 8.0 * abs(val_metrics["val_pos_r_med"] - 0.90)
            + 12.0 * val_metrics["val_hue_loss"]
            + 0.5 * abs(val_metrics["val_skin_dL_ok"])
            + 0.35 * val_metrics["val_same_preset_mae_u8"]
        )
        dt = time.monotonic() - t0
        rec = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(ep_losses)), 5),
            "lr": round(float(opt.param_groups[1]["lr"]), 7),
            "val_select_score": round(float(val_select_score), 5),
            "buckets": dict(bucket_counts),
            "elapsed_s": round(dt, 1),
            **{k: round(v, 5) for k, v in val_metrics.items()},
        }
        history.append(rec)
        print(
            f"[ep{epoch:02d}] train={rec['train_loss']:.4f} val_mae={rec['val_rgb_mae_u8']:.2f}u8 "
            f"sel={rec['val_select_score']:.2f} sp_id={rec['val_same_preset_mae_u8']:.2f}u8 "
            f"val_pos_r={rec['val_pos_r_med']:.3f} dis={rec['val_disent_loss']:.4f} "
            f"shuf={rec['val_shuf_grid_diff']:.3f} id_max={rec['val_id_max_u8']:.4f}u8 dt={dt:.1f}s",
            flush=True,
        )

        ckpt_payload = {"epoch": epoch, "ema": ema_model.state_dict(), "val": val_metrics, "arch_cfg": vars(model.cfg)}
        if val_metrics["val_pos_r_med"] >= 0.78:
            if (not reached_amp_gate) or (val_select_score < best_score):
                reached_amp_gate = True
                best_score = val_select_score
                torch.save(ckpt_payload, run_dir / "best_ema.pt")
        elif (not reached_amp_gate) and (val_select_score < best_fallback_score):
            best_fallback_score = val_select_score
            torch.save(ckpt_payload, run_dir / "best_ema.pt")

        if epoch % 4 == 0 or epoch == args.epochs:
            ckpt_p = run_dir / f"ep{epoch:02d}_ema.pt"
            torch.save(ckpt_payload, ckpt_p)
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

    best_ckpt = torch.load(run_dir / "best_ema.pt", map_location="cpu", weights_only=True)
    best_cfg = SpatialColorMatchConfig(**best_ckpt["arch_cfg"]) if isinstance(best_ckpt.get("arch_cfg"), dict) else cfg
    best_net = SpatialColorMatchNet(best_cfg, pretrained=False)
    best_net.load_state_dict(best_ckpt["ema"], strict=True)
    best_onnx = run_dir / "ai_color_match.onnx"
    best_rep = export_ai_color_match_onnx(
        best_net,
        best_onnx,
        checkpoint_sha256=sha256_file(run_dir / "best_ema.pt"),
        extra_meta={"epoch": int(best_ckpt["epoch"]), "val": best_ckpt["val"]},
        run_bench=True,
    )
    best_onnx.with_name(best_onnx.name + ".export.json").write_text(json.dumps(best_rep, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] best ep{best_ckpt['epoch']} exported -> {best_onnx}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preflight", action="store_true", help="Run forkserver, oracle convergence & ONNX parity checks")
    ap.add_argument("--manifest", required=True, help="Portable manifest.json created by prepare_index.py")
    ap.add_argument("--out-dir", default="./runs/ai_color_match")
    ap.add_argument("--no-pretrained", action="store_true", help="Skip torchvision MobileNetV3 ImageNet init (offline tests)")
    ap.add_argument("--resume-ema", default="", help="Optional EMA checkpoint path for warm-start")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--samples-per-epoch", type=int, default=8000)
    ap.add_argument("--val-samples", type=int, default=240)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--encoder-lr-scale", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261231)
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
