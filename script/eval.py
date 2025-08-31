# script/eval.py
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.config import Config as cfg
from src.utils import seed_everything, get_device, ensure_dir
from src.data import build_transforms, stratified_split, PneumoPNGDataset, _seed_worker
from src.metrics import hard_dice, iou_score
from torch.utils.data import DataLoader
from src.infer_utils import load_best_model, pick_threshold, upsample_to
from script.infer_dicom import remove_small_components, morphological_close


@torch.no_grad()
def image_level_confusion(model, loader, thr=0.5, area_thr_frac=5e-6, min_pixels=4):
    """
    Image-level presence confusion at a given probability threshold.
    A prediction counts as 'present' if predicted-positive pixels >= max(area_thr_frac * H*W, min_pixels).
    """
    model.eval()
    FP = TP = FN = TN = 0
    dev = next(model.parameters()).device
    for xb, yb in tqdm(loader, leave=False, desc="image-confusion"):
        xb, yb = xb.to(dev), yb.to(dev)

        logits = model(xb)
        p = (torch.sigmoid(logits) > thr).float()

        # post-process each predicted mask
        B, _, H, W = p.shape
        masks = []
        for i in range(B):
            mask_np = p[i, 0].cpu().numpy().astype("uint8")
            min_area = max(64, int(0.00005 * H * W))
            mask_np = remove_small_components(mask_np, min_area=min_area)
            mask_np = morphological_close(mask_np, k=3, iters=1)
            masks.append(torch.from_numpy(mask_np).unsqueeze(0)) # [1,H,W]
        p = torch.stack(masks, dim=0).to(logits.device).float() # [B,1,H,W]

        area_thr = max(int(area_thr_frac * H * W), int(min_pixels))
        has_pred = (p.view(B, -1).sum(1) >= area_thr)
        has_true = (yb.view(B, -1).sum(1) >= area_thr)

        FP += int(((has_pred == 1) & (has_true == 0)).sum())
        TP += int(((has_pred == 1) & (has_true == 1)).sum())
        FN += int(((has_pred == 0) & (has_true == 1)).sum())
        TN += int(((has_pred == 0) & (has_true == 0)).sum())
    return dict(FP=FP, TP=TP, FN=FN, TN=TN)


@torch.no_grad()
def pixel_level_fp_stats(model, loader, thr=0.5, orig_size=(1024, 1024)):
    """Average false-positive pixel burden on negative images, scaled to original size (e.g., 1024x1024)."""
    model.eval()
    dev = next(model.parameters()).device
    fp_pixels_total = 0
    neg_images = 0
    per_img = []
    for xb, yb in tqdm(loader, leave=False, desc="pixel-FP"):
        xb, yb = xb.to(dev), yb.to(dev)
        logits = model(xb)

        # Upsample both prediction & GT to original size
        p_up = upsample_to(torch.sigmoid(logits), size_hw=orig_size)
        t_up = upsample_to(yb, size_hw=orig_size)

        p = (p_up > thr).float()

        # post-process each predicted mask
        B, _, H, W = p.shape
        masks = []
        for i in range(B):
            mask_np = p[i, 0].cpu().numpy().astype("uint8")
            min_area = max(64, int(0.00005 * H * W))
            mask_np = remove_small_components(mask_np, min_area=min_area)
            mask_np = morphological_close(mask_np, k=3, iters=1)
            masks.append(torch.from_numpy(mask_np).unsqueeze(0)) # [1,H,W]
        p = torch.stack(masks, dim=0).to(logits.device).float() # [B,1,H,W]

        t = (t_up > 0.5).float()

        is_neg = (t.view(B, -1).sum(1) == 0)
        if is_neg.any():
            neg_images += int(is_neg.sum())
            fp = ((p[is_neg] == 1) & (t[is_neg] == 0)).sum(dim=[1, 2, 3]).to(torch.float32)
            fp_pixels_total += int(fp.sum().item())
            per_img += fp.tolist()

    mean_fp = fp_pixels_total / max(1, neg_images)
    median_fp = float(torch.median(torch.tensor(per_img)).item()) if per_img else 0.0
    return dict(
        fp_pixels_total=fp_pixels_total,
        neg_images=neg_images,
        mean_fp_pixels_per_negative_image=mean_fp,
        median_fp_pixels_per_negative_image=median_fp
    )


@torch.no_grad()
def evaluate_scalar(model, loader, thr=0.5, orig_size=(1024, 1024)):
    """Mean Dice/IoU over the set at a fixed probability threshold, scaled to original size."""
    model.eval()
    dev = next(model.parameters()).device
    n = 0
    dice_sum = 0.0
    iou_sum = 0.0
    for xb, yb in tqdm(loader, leave=False, desc="dice/iou"):
        xb, yb = xb.to(dev), yb.to(dev)
        logits = model(xb)

        # Upsample both prediction & GT
        logit_up = upsample_to(logits, size_hw=orig_size)
        yb_up = upsample_to(yb, size_hw=orig_size)

        # threshold + post-process
        p = (torch.sigmoid(logit_up) > thr).float()

        B, _, H, W = p.shape
        masks = []
        for i in range(B):
            mask_np = p[i, 0].cpu().numpy().astype("uint8")
            min_area = max(64, int(0.00005 * H * W))
            mask_np = remove_small_components(mask_np, min_area=min_area)
            mask_np = morphological_close(mask_np, k=3, iters=1)
            masks.append(torch.from_numpy(mask_np).unsqueeze(0))  # [1,H,W]
        p = torch.stack(masks, dim=0).to(logits.device).float()    # [B,1,H,W]

        bs = xb.size(0)
        # hard_dice / iou_score expect 'logits' then apply sigmoid>thr inside.
        # Passing a binary mask works because sigmoid(0)=0.5 (not >0.5) and sigmoid(1)=0.73 (>0.5).
        dice_sum += hard_dice(p, yb_up, thr=0.5).item() * bs
        iou_sum  += iou_score(p, yb_up, thr=0.5).item() * bs
        n += bs
    return (dice_sum / max(1, n)), (iou_sum / max(1, n))


def parse_args():
    ap = argparse.ArgumentParser()
    # Model / checkpoint
    ap.add_argument("--ckpt", type=str, default=None,
                    help="Path to best.pt (defaults to cfg.out_dir/best.pt)")
    ap.add_argument("--arch", type=str, default=None,
                    choices=["txv_unet", "resnet34_unet"],
                    help="Force architecture if auto-detection fails")

    # Evaluation dataset (PNG)
    ap.add_argument("--eval_csv", type=str, 
                    default="./pneumothorax_segmentation/data/stage_1/siim-acr-pneumothorax/stage_1_test_images.csv",
                    help="CSV with columns ['new_filename','has_pneumo'] for INTERNAL TEST. "
                         "If omitted, falls back to val-split of cfg.train_csv.")
    ap.add_argument("--img_dir", type=str, 
                    default="./pneumothorax_segmentation/data/stage_1/siim-acr-pneumothorax/png_images",
                    help="Override image dir (defaults to cfg.img_dir).")
    ap.add_argument("--mask_dir", type=str, 
                    default="./pneumothorax_segmentation/data/stage_1/siim-acr-pneumothorax/png_masks",
                    help="Override mask dir (defaults to cfg.mask_dir).")
    ap.add_argument("--batch_size", type=int, default=None,
                    help="Override batch size for eval only (defaults to cfg.batch_size).")
    ap.add_argument("--num_workers", type=int, default=None,
                    help="Override num_workers for eval only (defaults to cfg.num_workers).")

    # Thresholds
    ap.add_argument("--thr", type=float, default=None,
                    help="Fixed probability threshold (skip sweep).")
    ap.add_argument("--use_trained_best_thr", action="store_true",
                    help="Also evaluate exactly at the threshold saved during training (best_metrics.json).")
    ap.add_argument("--thr_min", type=float, default=0.10)
    ap.add_argument("--thr_max", type=float, default=0.90)
    ap.add_argument("--thr_steps", type=int, default=17)

    # Presence criterion
    ap.add_argument("--area_thr_frac", type=float, default=5e-6)
    ap.add_argument("--min_pixels", type=int, default=8)

    # Output
    ap.add_argument("--out_csv", type=str, default=None,
                    help="Optional output CSV path (default: cfg.out_dir/eval_confusion.csv)")
    return ap.parse_args()


def _build_eval_loader(df_eval: pd.DataFrame, img_dir: str, mask_dir: str,
                       img_size: int, batch_size: int, num_workers: int, seed: int):
    _, infer_tf = build_transforms(img_size)
    ds = PneumoPNGDataset(df_eval, img_dir, mask_dir, transform=infer_tf, mode="eval")
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False, persistent_workers=False,
        worker_init_fn=_seed_worker, generator=torch.Generator().manual_seed(seed)
    )
    return loader


def main():
    args = parse_args()
    seed_everything(cfg.seed)
    device = get_device()

    # Resolve paths / settings
    ckpt_path = Path(args.ckpt or (Path(cfg.out_dir) / "best.pt")).resolve()
    out_csv = Path(args.out_csv) if args.out_csv else (Path(cfg.out_dir) / "eval_confusion.csv")
    img_dir = args.img_dir or cfg.img_dir
    mask_dir = args.mask_dir or cfg.mask_dir
    bs = args.batch_size or cfg.batch_size
    nw = args.num_workers or cfg.num_workers

    # ----- Dataset -----
    if args.eval_csv:
        df_eval = pd.read_csv(args.eval_csv)
        print(f"[eval] Using INTERNAL TEST CSV: {args.eval_csv} (n={len(df_eval)})")
    else:
        # fall back to the same split recipe as training
        df_all = pd.read_csv(cfg.train_csv)
        _, df_eval = stratified_split(df_all, test_size=0.2, seed=cfg.seed)
        print(f"[eval] Using VALIDATION split from cfg.train_csv (n={len(df_eval)})")

    loader = _build_eval_loader(df_eval, img_dir, mask_dir, cfg.img_size, bs, nw, cfg.seed)

    # ----- Model (auto-detect arch from ckpt; allow override) -----
    model = load_best_model(str(ckpt_path), device, arch=args.arch)

    # ----- Thresholds to evaluate -----
    rows = []
    eval_specs = []

    # 1) If fixed threshold is provided, evaluate only that.
    if args.thr is not None:
        eval_specs.append(("fixed", float(args.thr)))

    # 2) Optionally evaluate at trained-best threshold (from best_metrics.json next to ckpt).
    if args.use_trained_best_thr:
        run_dir = ckpt_path.parent
        thr_best = pick_threshold(run_dir, fallback=0.9)
        eval_specs.append(("trained_best", float(thr_best)))

    # 3) Sweep (only if no fixed threshold was given)
    if args.thr is None:
        thrs = np.linspace(args.thr_min, args.thr_max, args.thr_steps).tolist()
        for t in thrs:
            eval_specs.append(("grid", float(t)))

    # ----- Run evaluations -----
    for label, t in eval_specs:
        d_img = image_level_confusion(
            model, loader, thr=t,
            area_thr_frac=args.area_thr_frac, min_pixels=args.min_pixels
        )
        d_px = pixel_level_fp_stats(model, loader, thr=t)
        dice, iou = evaluate_scalar(model, loader, thr=t)

        rows.append(dict(
            source=label,
            thr=t,
            **d_img,
            sensitivity=d_img["TP"] / max(1, d_img["TP"] + d_img["FN"]),
            specificity=d_img["TN"] / max(1, d_img["TN"] + d_img["FP"]),
            FPs_per_image=d_img["FP"] / max(1, (d_img["TP"] + d_img["FP"] + d_img["FN"] + d_img["TN"])),
            pixel_FP_mean_on_neg=d_px["mean_fp_pixels_per_negative_image"],
            pixel_FP_median_on_neg=d_px["median_fp_pixels_per_negative_image"],
            dice=dice,
            iou=iou,
        ))

    # ----- Save -----
    ensure_dir(out_csv.parent)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved: {out_csv.resolve()}")

if __name__ == "__main__":
    main()