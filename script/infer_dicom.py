# script/infer_dicom.py
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import argparse
from pathlib import Path
import os
import pydicom
import torch
import pandas as pd
from tqdm.auto import tqdm
import numpy as np
import cv2
from glob import glob

from src.config import Config as cfg
from src.data import build_transforms, build_dicom_loader
from src.infer_utils import load_best_model, pick_threshold, binarise_logits, upsample_to, rle_encode
from src.utils import get_device

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Path to best.pt")
    ap.add_argument("--dcm_dir", type=str, default=None, help="Directory containing .dcm files (defaults to cfg.dcm_dir)")
    ap.add_argument("--out_csv", type=str, default="submission.csv", help="Output CSV path")
    ap.add_argument("--thr", type=float, default=None, help="Override threshold (else read from metrics or 0.5)")
    ap.add_argument("--arch", type=str, default=None, choices=["txv_unet", "resnet34_unet"],
                    help="Force architecture if auto-detection fails")
    return ap.parse_args()

def remove_small_components(mask_2d: np.ndarray, min_area: int = 128) -> np.ndarray:
    """
    mask_2d: [H,W] uint8 in {0,1}
    returns cleaned mask (uint8 {0,1})
    """
    if mask_2d.dtype != np.uint8:
        mask_2d = mask_2d.astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_2d, connectivity=8)
    if num <= 1:
        return mask_2d
    keep = np.zeros_like(mask_2d, dtype=np.uint8)
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            keep[labels == i] = 1
    return keep

def morphological_close(mask_2d: np.ndarray, k: int = 3, iters: int = 1) -> np.ndarray:
    """
    Small closing to connect thin pleural lines. Keep very conservative.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(mask_2d.astype(np.uint8)*255, cv2.MORPH_CLOSE, kernel, iterations=iters)
    return (closed > 127).astype(np.uint8)

@torch.no_grad()
def main():
    args = parse_args()
    device = get_device()

    # Resolve dcm_dir (CLI overrides config)
    dcm_dir = args.dcm_dir or cfg.dcm_dir
    if not dcm_dir:
        raise ValueError("No DICOM directory set. Provide --dcm_dir or set cfg.dcm_dir in src/config.py.")
    dcm_dir = str(Path(dcm_dir).resolve())
    if not os.path.isdir(dcm_dir):
        raise FileNotFoundError(f"DICOM directory not found: {dcm_dir}")

    # Threshold: prefer metrics next to the given ckpt; else CLI; else 0.6
    ckpt_path = Path(args.ckpt).resolve()
    run_dir = ckpt_path.parent
    thr = args.thr if args.thr is not None else pick_threshold(run_dir, fallback=0.6)
    print(f"Using threshold: {thr:.3f}")

    # sanity check
    all_dcms = sorted(glob(os.path.join(dcm_dir, "**", "*.dcm"), recursive=True))
    if not all_dcms:
        print(f"Warning: no .dcm files detected under {dcm_dir}")

    # Transforms + loader
    _, infer_tf = build_transforms(cfg.img_size)
    loader = build_dicom_loader(dcm_dir, infer_tf, batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    print(f"Found {len(loader.dataset)} DICOMs in: {dcm_dir}")

    # Model
    model = load_best_model(str(ckpt_path), device, arch=args.arch)

    # Inference + RLE writing
    records = []
    for xb, paths in tqdm(loader, desc="DICOM inference"):
        xb = xb.to(device)                 # [B,1,h,w]
        logits = model(xb)                 # [B,1,h,w] (network size)
        for i, p in enumerate(paths):
            # Original H,W
            dcm = pydicom.dcmread(p, stop_before_pixels=False)
            H, W = dcm.pixel_array.shape[:2]
            
            # Upsample and binarise
            logit_i = logits[i:i+1]                      # [1,1,h,w]
            logit_up = upsample_to(logit_i, (H, W))      # [1,1,H,W]
            mask_i = binarise_logits(logit_up, thr=thr)[0, 0].cpu().numpy().astype(np.uint8)  # [H,W] in {0,1}
            
            # --- clean small blobs first ---
            # Pick a size that’s a tiny fraction of the image; e.g., ~0.005% of H*W, but not below 64 px
            min_area = max(64, int(0.00005 * H * W))
            mask_i = remove_small_components(mask_i, min_area=min_area)

            # --- OPTIONAL: very light closing (k=3, iters=1) ---
            mask_i = morphological_close(mask_i, k=3, iters=1)

            # RLE per Kaggle
            image_id = os.path.splitext(os.path.basename(p))[0]
            rle = rle_encode(mask_i)  # "-1" if empty
            records.append({"ImageId": image_id, "EncodedPixels": rle})

    sub = pd.DataFrame(records, columns=["ImageId", "EncodedPixels"])
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_csv, index=False)
    print(f"Submission saved to: {out_csv.resolve()}")

if __name__ == "__main__":
    main()