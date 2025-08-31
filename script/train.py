# script/train.py
import argparse, json, os
import pandas as pd
import torch
import cv2
from pathlib import Path
import albumentations, numpy as np, pydicom, torchxrayvision as xrv, sys, platform

from src.config import Config as cfg   # now directly using class
from src.utils import seed_everything, get_device, SimpleLogger, ensure_dir
from src.data import build_transforms, stratified_split, build_dataloaders
from src.model import build_model
from src.trainer import train_fit

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dummy", type=str, default="")  
    return ap.parse_args()

def _cfg_to_dict(cfg):
    out = {}
    for k, v in cfg.__dict__.items():
        if k.startswith("__"): continue
        if isinstance(v, type):  # nested classes like Optim, Scheduler
            out[k] = {kk: vv for kk, vv in v.__dict__.items() if not kk.startswith("__")}
        else:
            out[k] = v
    return out

def estimate_fg_from_masks(train_df: pd.DataFrame, mask_dir: str, max_items: int = 2000) -> float:
    tot_pix = 0
    pos_pix = 0
    # Deterministic order:
    names = list(train_df["new_filename"])
    for i, name in enumerate(names[:max_items]):
        msk_path = Path(mask_dir) / name
        m = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
        if m is None: 
            continue
        pos_pix += int((m > 0).sum())
        tot_pix += int(m.size)
    return (pos_pix / max(tot_pix, 1))

def main():
    args = parse_args()

    # (Optional) adjust epochs based on img_size
    if cfg.img_size > 256 and cfg.freeze_epochs == 2:
        cfg.freeze_epochs = 1
    if cfg.img_size > 256 and cfg.ft_epochs == 30:
        cfg.ft_epochs = 40

    # reproducibility + device
    seed_everything(cfg.seed)
    device = get_device()
    ensure_dir(cfg.out_dir)
    logger = SimpleLogger(cfg.out_dir)

    # log the versions
    env_info = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "torch": torch.__version__,
    "albumentations": albumentations.__version__,
    "opencv": cv2.__version__,
    "numpy": np.__version__,
    "pydicom": pydicom.__version__,
    "torchxrayvision": xrv.__version__,
    }
    logger.log(phase="env", **env_info)
    with open(Path(cfg.out_dir) / "env_versions.json", "w") as f:
        json.dump(env_info, f, indent=2)

    # log the configuration
    with open(Path(cfg.out_dir) / "config_snapshot.json", "w") as f:
        json.dump(_cfg_to_dict(cfg), f, indent=2)

    # ----- Data -----
    df = pd.read_csv(cfg.train_csv)
    train_df, val_df = stratified_split(df, test_size=0.2, seed=cfg.seed)

    # Safety: ensure that at least one batch with drop_last=True can be formed
    assert len(train_df) >= cfg.batch_size, (
        f"Batch size ({cfg.batch_size}) exceeds training set size ({len(train_df)}). "
        f"Lower cfg.batch_size or set drop_last=False."
    )

    train_tf, infer_tf = build_transforms(cfg.img_size)
    train_loader, val_loader, test_loader, train_ds = build_dataloaders(
        train_df, val_df, cfg.test_csv, cfg.img_dir, cfg.mask_dir,
        train_tf, infer_tf, cfg.batch_size, cfg.num_workers, cfg.seed,
        wrs_pos_ratio=getattr(cfg, "wrs_pos_ratio", 0.26),
    )

    # ----- Model -----
    model = build_model(cfg).to(device)

    # ----- POS_WEIGHT (for class imbalance) -----
    fg = estimate_fg_from_masks(train_df, cfg.mask_dir, max_items=2000)
    pos_w_val = float(min(max((1.0 - max(fg, 1e-6)) / max(fg, 1e-6), 1.0), 20.0))
    pos_weight = torch.tensor([pos_w_val], device=device)
    print(f"Foreground fraction ~= {fg:.8f} -> POS_WEIGHT={pos_w_val:.2f}")

    # ----- Training -----
    best_val, best_path = train_fit(
        model, train_loader, val_loader, device,
        cfg, cfg.out_dir, logger, pos_weight,
        train_ds=train_ds, train_df=train_df
    )
    print(f"Best {cfg.save_best_metric}: {best_val:.4f} | saved: {best_path}")

    # ----- Save summary -----
    with open(Path(cfg.out_dir) / "run_summary.json", "w") as f:
        json.dump({"best_metric": cfg.save_best_metric,
                   "best_value": float(best_val),
                   "best_ckpt": best_path}, f, indent=2)

if __name__ == "__main__":
    main()