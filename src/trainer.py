# src/trainer.py
import pandas as pd
import json, math
from pathlib import Path
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.amp import GradScaler, autocast
from tqdm.auto import tqdm

from .utils import SimpleLogger
from torch.utils.data import DataLoader
from .data import make_annealed_sampler_no_replacement, _seed_worker
from .metrics import (
    soft_dice, hard_dice, presence_accuracy,
    bce_with_logits, bce_dice_boundary_loss,
    iou_score
)

# ===== Scheduler =====
def make_warmup_cosine_scheduler(opt, total_epochs, warmup_epochs=0, eta_min=1e-6):
    if total_epochs is None or total_epochs <= 1:
        return None
    warmup_epochs = int(max(0, min(warmup_epochs, total_epochs - 1)))
    if warmup_epochs == 0:
        return CosineAnnealingLR(opt, T_max=total_epochs, eta_min=eta_min)

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(opt, lr_lambda)

# ===== Train / Validate one epoch =====
def run_epoch(model, loader, device, optimiser, scaler: GradScaler,
              use_amp: bool, pos_weight: torch.Tensor, train: bool,
              progress: bool = True, epoch: int | None = None, phase: str = "train",
              accum_steps: int = 1, thr_train: float = 0.5):

    model.train(train)
    loss_meter = dice_soft_meter = dice_hard_meter = pres_meter = iou_meter = 0.0
    bce_meter = dicec_meter = bdry_meter = 0.0
    seen = 0

    pbar = tqdm(loader, disable=not progress, leave=False, desc=f"{phase} e{epoch}")
    if train:
        optimiser.zero_grad(set_to_none=True)

    for it, (xb, yb) in enumerate(pbar):
        xb, yb = xb.to(device), yb.to(device)
        bs = xb.size(0)

        with autocast(
            device_type=device.type,
            dtype=(torch.float16 if device.type == "cuda" else torch.bfloat16),
            enabled=use_amp
        ):
            logits = model(xb)
            loss, (bce_c, dice_c, bdry_c) = bce_dice_boundary_loss(logits, yb, pos_weight=pos_weight)

        # --- gradient accumulate ---
        if train:
            loss_scaled = loss / max(1, accum_steps)
            if use_amp:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            do_step = ((it + 1) % max(1, accum_steps) == 0) or (it + 1 == len(loader))
            if do_step:
                if use_amp:
                    scaler.unscale_(optimiser)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimiser)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimiser.step()
                optimiser.zero_grad(set_to_none=True)

        # meters
        with torch.no_grad():
            loss_meter      += loss.item() * bs
            dice_soft_meter += soft_dice(logits, yb).item() * bs
            dice_hard_meter += hard_dice(logits, yb, thr=thr_train).item() * bs
            pres_meter      += presence_accuracy(logits, yb, prob_thr=thr_train).item() * bs
            iou_meter       += iou_score(logits, yb, thr=thr_train).item() * bs
            seen += bs
            bce_meter  += float(bce_c)  * bs
            dicec_meter += float(dice_c) * bs
            bdry_meter += float(bdry_c) * bs

        pbar.set_postfix({
            "loss":     f"{loss_meter/max(1,seen):.4f}",
            "dice_s":   f"{dice_soft_meter/max(1,seen):.4f}",
            "dice_h":   f"{dice_hard_meter/max(1,seen):.4f}",
            "iou":      f"{iou_meter/max(1,seen):.4f}",
            "acc":      f"{pres_meter/max(1,seen):.4f}",
            "bce":      f"{bce_meter/max(1,seen):.4f}",
            "bdry":     f"{bdry_meter/max(1,seen):.4f}",
        })

    return {
        "loss": loss_meter / max(1, seen),
        "dice": dice_soft_meter / max(1, seen), # soft dice
        "dice_hard": dice_hard_meter / max(1, seen), 
        "iou":  iou_meter  / max(1, seen),
        "presence_acc": pres_meter / max(1, seen),
        "bce": bce_meter / max(1, seen),
        "bdry": bdry_meter / max(1, seen),
    }

@torch.no_grad()
def evaluate(model, loader, device, pos_weight, epoch=0,
             thr_min=0.10, thr_max=0.90, thr_steps=17, progress: bool = True):
    model.eval()
    loss_meter = dice05_meter = iou05_meter = pres_meter = 0.0
    seen = 0
    thr_grid = torch.linspace(thr_min, thr_max, steps=thr_steps).tolist()
    dice_by_thr = [0.0 for _ in thr_grid]
    iou_by_thr  = [0.0 for _ in thr_grid]

    pbar = tqdm(loader, disable=not progress, leave=False, desc=f"valid e{epoch}")
    for xb, yb in pbar:
        xb, yb = xb.to(device), yb.to(device)
        bs = xb.size(0)
        logits = model(xb)

        loss_total, _ = bce_dice_boundary_loss(logits, yb, pos_weight=pos_weight)
        loss_meter += loss_total.item() * bs

        dice05 = hard_dice(logits, yb, thr=0.5).item()
        iou05  = iou_score(logits, yb, thr=0.5).item()
        acc    = presence_accuracy(logits, yb).item()

        dice05_meter += dice05 * bs
        iou05_meter  += iou05  * bs
        pres_meter   += acc    * bs
        seen += bs

        pbar.set_postfix({
            "val_loss": f"{loss_meter/max(1,seen):.4f}",
            "dice@0.5": f"{dice05_meter/max(1,seen):.4f}",
            "iou@0.5":  f"{iou05_meter/max(1,seen):.4f}",
            "acc":      f"{pres_meter/max(1,seen):.4f}",
        })

        for j, t in enumerate(thr_grid):
            dice_by_thr[j] += hard_dice(logits, yb, thr=float(t)).item() * bs
            iou_by_thr[j]  += iou_score(logits, yb, thr=float(t)).item() * bs

    loss_mean = loss_meter / max(1, seen)
    dice05    = dice05_meter / max(1, seen)
    iou05     = iou05_meter  / max(1, seen)
    pres_acc  = pres_meter   / max(1, seen)

    d_means = [v / max(1, seen) for v in dice_by_thr]
    i_means = [v / max(1, seen) for v in iou_by_thr]
    best_idx_d = int(np.argmax(d_means))
    best_idx_i = int(np.argmax(i_means))
    best_thr_d = float(thr_grid[best_idx_d])
    best_thr_i = float(thr_grid[best_idx_i])
    best_d     = float(d_means[best_idx_d])
    best_iou   = float(i_means[best_idx_i])

    print(f"[valid e{epoch}] "
          f"Dice@0.5={dice05:.3f} (best {best_d:.3f} @ {best_thr_d:.2f}) | "
          f"IoU@0.5={iou05:.3f} (best {best_iou:.3f} @ {best_thr_i:.2f})")

    return loss_mean, dice05, pres_acc, best_d, best_thr_d, iou05, best_iou, best_thr_i

def _rebuild_train_loader(train_ds, sampler, batch_size: int, num_workers: int, seed: int):
    return DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=False,
        drop_last=True,  # safe because epoch_size is rounded to a multiple of batch_size
        worker_init_fn=_seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )

# ===== Full fit (freeze -> finetune) =====
def train_fit(model, train_loader, val_loader, device, cfg, out_dir: str,
              logger: SimpleLogger, pos_weight: torch.Tensor, *,
              train_ds=None, train_df: pd.DataFrame | None = None):

    metric_name = getattr(cfg, "save_best_metric", "val_loss")
    best_val = -float("inf") if metric_name in ("val_best_dice", "val_dice") else float("inf")
    best_thr_dice = 0.5
    scaler = GradScaler(enabled=(cfg.use_amp and device.type == "cuda"))
    best_state = None
    history = []
    
    # --- helpers to read anneal_r from config ---
    def _resolve_epoch_size(arg, N, bs):
        """
        None -> use full N.
        float (0,1] -> fraction of N.
        int >=1 -> capped at N.
        Then round DOWN to a multiple of batch size to avoid drop_last discards.
        """
        if N <= 0:
            return None
        if arg is None:
            ep = N
        elif isinstance(arg, float) and 0.0 < arg <= 1.0:
            ep = max(1, int(round(arg * N)))
        elif isinstance(arg, int) and arg >= 1:
            ep = min(arg, N)
        else:
            ep = N
        # keep whole batches
        ep = max(bs, (ep // bs) * bs)
        return ep

    def _get_anneal_pair(cfg, phase: str, default_pair, bs: int):
        """
        Look for cfg.anneal_r first; if absent, read cfg.Scheduler.anneal_r.
        Returns (r_start, r_end, epoch_size_int or None).
        """
        d = getattr(cfg, "anneal_r", None)
        if d is None:
            d = getattr(getattr(cfg, "Scheduler", object), "anneal_r", {}) or {}
        pair = d.get(phase, default_pair)
        try:
            r0, r1 = float(pair[0]), float(pair[1])
        except Exception:
            r0, r1 = default_pair
        N = len(train_df) if train_df is not None else 0
        ep_size = _resolve_epoch_size(d.get("epoch_size", None), N, bs)
        return r0, r1, ep_size
    
    # Always start with encoder frozen; (optionally) unfreeze later.
    for p in model.enc.parameters():
        p.requires_grad = False

    # ===== FROZEN PHASE (optional) =====
    if cfg.freeze_epochs > 0:
        opt = AdamW([p for p in model.parameters() if p.requires_grad],
                    lr=3e-4, weight_decay=cfg.Optim.weight_decay)
        sched = make_warmup_cosine_scheduler(opt, total_epochs=cfg.freeze_epochs, warmup_epochs=0,
                                             eta_min=cfg.Scheduler.eta_min)

        print("\n=== FROZEN PHASE ===")
        for e in range(cfg.freeze_epochs):
            if getattr(cfg, "use_annealed_sampler", True):
                r0, r1, ep_size = _get_anneal_pair(cfg, "frozen", default_pair=(0.45, 0.30), bs=cfg.batch_size)
                sampler_e, r_tgt, r_used, ep_size, r_max = make_annealed_sampler_no_replacement(
                    train_df=train_df,
                    epoch=e,
                    total_epochs=cfg.freeze_epochs,
                    r_start=r0,
                    r_end=r1,
                    seed=cfg.seed,
                    epoch_size=ep_size,
                )
                train_loader = _rebuild_train_loader(train_ds, sampler_e, cfg.batch_size, cfg.num_workers, cfg.seed)
                print(f"[frozen e{e}] target r={r_tgt:.2f} -> used r={r_used:.2f} (max ≈ {r_max:.2f}); epoch_size={ep_size}; duplicates=0")
            else:
                # keep the original WRS loader from build_dataloaders
                r_tgt = r_used = r_max = None
                ep_size = len(train_loader.dataset)
                print(f"[frozen e{e}] using WeightedRandomSampler baseline (replacement=True).")

            tr = run_epoch(model, train_loader, device, opt, scaler, cfg.use_amp, pos_weight,
                           train=True, accum_steps=getattr(cfg, "accum_steps", 1), thr_train=0.5)
            eva = evaluate(model, val_loader, device, pos_weight, epoch=e)
            va_l, va_d, va_p, va_bd, va_bthr_d, va_iou05, va_biou, va_bthr_i = eva

            # choose best
            if metric_name == "val_loss":
                candidate, better = va_l, (va_l < best_val - 1e-4)
            elif metric_name == "val_best_dice":
                candidate, better = va_bd, (va_bd > best_val + 1e-4)
            else:  # "val_dice"
                candidate, better = va_d, (va_d > best_val + 1e-4)

            if better:
                best_val = candidate
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_thr_dice = va_bthr_d

            if sched: sched.step()
            logger.log(
                phase="frozen", epoch=e, **{f"train_{k}": v for k, v in tr.items()},
                val_loss=va_l, val_dice=va_d, val_iou=va_iou05, val_presence_acc=va_p,
                val_best_dice=va_bd, val_best_dice_thr=va_bthr_d,
                val_best_iou=va_biou,  val_best_iou_thr=va_bthr_i,
                lr=opt.param_groups[0]["lr"],
                r_target=r_tgt, r_used=r_used, epoch_size=ep_size, max_feasible_r=r_max
            )
            history.append({
                "phase": "frozen", "epoch": e,
                "train_loss": tr["loss"], "train_dice_soft": tr["dice"], "train_dice_hard": tr["dice_hard"],
                "train_iou@0.5": tr["iou"], "train_presence_acc": tr["presence_acc"],
                "train_bce": tr["bce"], "train_boundary": tr["bdry"],
                "val_loss": va_l, "val_dice@0.5": va_d, "val_iou@0.5": va_iou05,
                "val_presence_acc": va_p, "val_best_dice": va_bd, "val_best_dice_thr": va_bthr_d,
                "val_best_iou": va_biou, "val_best_iou_thr": va_bthr_i,
                "lr_enc": opt.param_groups[0]["lr"], "lr_dec": None,
                "r_target": r_tgt, "r_used": r_used, "epoch_size": ep_size, "max_feasible_r": r_max,
            })
    else:
        print("\n=== FROZEN PHASE: skipped (freeze_epochs=0) ===")

    # ===== FINETUNE PHASE =====
    finetune_unfreeze_enc = bool(getattr(cfg, "finetune_unfreeze_enc", True))

    # Set requires_grad for encoder according to your plan
    for p in model.enc.parameters():
        p.requires_grad = finetune_unfreeze_enc

    # (Optional) sanity check: how many params are trainable?
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {n_trainable:,} / {n_total:,} "
          f"({'decoder-only' if not finetune_unfreeze_enc else 'encoder+decoder'})")

    enc_params = [p for n, p in model.named_parameters() if n.startswith("enc.") and p.requires_grad]
    dec_params = [p for n, p in model.named_parameters() if (not n.startswith("enc.")) and p.requires_grad]

    if finetune_unfreeze_enc and len(enc_params) > 0:
        opt = AdamW([
            {"params": enc_params, "lr": cfg.Optim.lr_enc},
            {"params": dec_params, "lr": cfg.Optim.lr_dec},
        ], weight_decay=cfg.Optim.weight_decay)
    else:
        opt = AdamW([{"params": dec_params, "lr": cfg.Optim.lr_dec}],
                    weight_decay=cfg.Optim.weight_decay)

    warmup_e = 1 if cfg.ft_epochs >= 3 else 0
    sched = make_warmup_cosine_scheduler(opt, total_epochs=cfg.ft_epochs, warmup_epochs=warmup_e,
                                         eta_min=cfg.Scheduler.eta_min)

    print("\n=== FINETUNE PHASE ===" + (" (ENCODER FROZEN)" if not finetune_unfreeze_enc else ""))
    bad = 0; patience = getattr(cfg, "early_stop_patience", 0)

    for e in range(cfg.ft_epochs):
        if getattr(cfg, "use_annealed_sampler", True):
            r0, r1, ep_size = _get_anneal_pair(cfg, "finetune", default_pair=(0.30, 0.22), bs=cfg.batch_size)
            sampler_e, r_tgt, r_used, ep_size, r_max = make_annealed_sampler_no_replacement(
                train_df=train_df,
                epoch=e,
                total_epochs=cfg.ft_epochs,  # <— concrete
                r_start=r0,
                r_end=r1,
                seed=cfg.seed + 100,
                epoch_size=ep_size,
            )
            train_loader = _rebuild_train_loader(train_ds, sampler_e, cfg.batch_size, cfg.num_workers, cfg.seed)
            print(f"[finetune e{e}] target r={r_tgt:.2f} -> used r={r_used:.2f} (max ≈ {r_max:.2f}); epoch_size={ep_size}; duplicates=0")
        else:
            r_tgt = r_used = r_max = None
            ep_size = len(train_loader.dataset)
            print(f"[finetune e{e}] using WeightedRandomSampler baseline (replacement=True).")

        tr = run_epoch(model, train_loader, device, opt, scaler, cfg.use_amp, pos_weight,
                       train=True, progress=cfg.progress, epoch=e, phase="train",
                       accum_steps=getattr(cfg, "accum_steps", 1), thr_train=0.5)
        eva = evaluate(model, val_loader, device, pos_weight, epoch=e, progress=cfg.progress)
        va_l, va_d, va_p, va_bd, va_bthr_d, va_iou05, va_biou, va_bthr_i = eva

        if metric_name == "val_loss":
            candidate = va_l; better = (candidate < best_val - 1e-4)
        elif metric_name == "val_best_dice":
            candidate = va_bd; better = (candidate > best_val + 1e-4)
        elif metric_name == "val_dice":
            candidate = va_d; better = (candidate > best_val + 1e-4)
        else:
            raise ValueError(f"Unknown save_best_metric: {metric_name}")

        if not np.isfinite(candidate):
            break

        if better:
            best_val = candidate
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_thr_dice = va_bthr_d
            bad = 0
        else:
            bad += 1
            print(f"No improvement on {metric_name}: {candidate:.4f} (best {best_val:.4f}) -> {bad}/{patience}")
            if patience and bad >= patience:
                print(f"Early stop (patience={patience}).")
                break

        if sched: sched.step()
        log_kwargs = dict(
            phase="finetune", epoch=e,
            **{f"train_{k}": v for k, v in tr.items()},
            val_loss=va_l, val_dice=va_d, val_iou=va_iou05, val_presence_acc=va_p,
            val_best_dice=va_bd, val_best_dice_thr=va_bthr_d,
            val_best_iou=va_biou,  val_best_iou_thr=va_bthr_i,
            r_target=r_tgt, r_used=r_used, epoch_size=ep_size, max_feasible_r=r_max
        )
        if finetune_unfreeze_enc and len(opt.param_groups) == 2:
            log_kwargs.update(lr0=opt.param_groups[0]["lr"], lr1=opt.param_groups[1]["lr"])
        else:
            log_kwargs.update(lr0=opt.param_groups[0]["lr"])
        logger.log(**log_kwargs)

        history.append({
            "phase": "finetune", "epoch": e,
            "train_loss": tr["loss"],
            "train_dice_soft": tr["dice"],
            "train_dice_hard": tr["dice_hard"],
            "train_iou@0.5": tr["iou"],
            "train_presence_acc": tr["presence_acc"],
            "train_bce": tr["bce"], "train_boundary": tr["bdry"],
            "val_loss": va_l, "val_dice@0.5": va_d, "val_iou@0.5": va_iou05,
            "val_presence_acc": va_p, "val_best_dice": va_bd, "val_best_dice_thr": va_bthr_d,
            "val_best_iou": va_biou, "val_best_iou_thr": va_bthr_i,
            "lr_enc": (opt.param_groups[0]["lr"] if finetune_unfreeze_enc and len(opt.param_groups)==2 else None),
            "lr_dec": (opt.param_groups[1]["lr"] if finetune_unfreeze_enc and len(opt.param_groups)==2 else opt.param_groups[0]["lr"]),
            "r_target": r_tgt, "r_used": r_used, "epoch_size": ep_size, "max_feasible_r": r_max,
        })

    if best_state is not None:
        model.load_state_dict(best_state)

    # save metrics history
    hist_df = pd.DataFrame(history)
    hist_path = str(Path(out_dir) / "metrics.csv")
    hist_df.to_csv(hist_path, index=False)

    best_summary = {
        "best_metric_name": metric_name,
        "best_metric_value": float(best_val),
        "best_ckpt": str(Path(out_dir) / "best.pt"),
        "best_val_best_thr": float(best_thr_dice),
    }
    with open(Path(out_dir) / "best_metrics.json", "w") as f:
        json.dump(best_summary, f, indent=2)

    best_path = str(Path(out_dir) / "best.pt")
    torch.save({"model": model.state_dict(), "cfg": cfg, "best_val": best_val}, best_path)

    return best_val, best_path