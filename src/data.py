# src/data.py
from typing import Union, Optional, Callable, Literal, Tuple
import os
import pandas as pd
import numpy as np
import cv2
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Sampler
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
from glob import glob
import random

def _seed_worker(worker_id: int):
    # Make randomness per-worker deterministic
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# ----- Dataset -----
class PneumoPNGDataset(Dataset):
    def __init__(
            self, 
            data: Union[str, pd.DataFrame], 
            img_dir: str,
            mask_dir: str, 
            transform: Optional[Callable] = None, 
            mode: Literal["train", "val", "test"] = "train"
        ):
        
        if isinstance(data, str):
            self.data = pd.read_csv(data)
        elif isinstance(data, pd.DataFrame):
            self.data = data.reset_index(drop=True)
        else:
            raise TypeError("Data must be a filepath or a pandas DataFrame.")
        
        if "new_filename" not in self.data.columns:
            raise ValueError("Expected column 'new_filename'.")
        if "has_pneumo" not in self.data.columns:
            raise ValueError("Expected column 'has_pneumo'.")
        
        self.img_dir, self.mask_dir, self.transform, self.mode = img_dir, mask_dir, transform, mode
        
    def __len__(self): return len(self.data)

    def __getitem__(self, idx: int):
        name = self.data.iloc[idx]["new_filename"]
        img_path = os.path.join(self.img_dir, name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None: raise FileNotFoundError(img_path)

        if (self.mask_dir is not None) and (self.mode != "test"):
            msk_path = os.path.join(self.mask_dir, name)
            mask = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
            if mask is None: mask = np.zeros_like(img, dtype=np.uint8)
        else:
            mask = np.zeros_like(img, dtype=np.uint8)

        if self.transform is not None:
            out = self.transform(image=img, mask=mask)
            x = out["image"].float()
            y = (out["mask"] > 0).float().unsqueeze(0)
        else:
            x = torch.from_numpy(img).unsqueeze(0).float()
            y = torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(0)
        return x, y

# ----- Transforms -----
def build_transforms(img_size: int):
    train_tf = A.Compose([
        A.Resize(img_size, img_size),
        # --- geometric changes ---
        A.Affine(
            translate_percent=(0.02, 0.02), # shift image up to ±2%
            scale=(0.95, 1.05), # zoom in/out up to ±5%
            rotate=(-5, 5), # rotate up to ±5°
            fit_output=False, # accept parts of the image being outside the image plane

            # how to fill the area outside the original images/masks
            interpolation=cv2.INTER_LINEAR, # image only; resampling of intensities in image; standard for greyscale CXRs
            mask_interpolation=cv2.INTER_NEAREST, # mask only; mask stays {0,1}
            mode=cv2.BORDER_CONSTANT, # image & mask
            cval=0, # image pad value (black)
            cval_mask=0, # mask pad value (background)
            
            p=0.7 # all transforms happen 70% of the time at the same time
        ),
        # --- intensity jitter ---
        A.OneOf([
            A.CLAHE(clip_limit=(1, 1.5), tile_grid_size=(8, 8), p=1.0),
            A.RandomBrightnessContrast(0.05, 0.05, p=1.0), # ±5% brightness/contrast
            A.RandomGamma(gamma_limit=(90, 110), p=1.0), # gamma correction ~0.9–1.1
        ], p=0.3),
        A.GaussNoise(var_limit=(3.0, 8.0), p=0.2),
        A.Normalize(mean=(0.5,), std=(0.25,), max_pixel_value=255.0),
        ToTensorV2(),
    ])
    infer_tf = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.5,), std=(0.25,), max_pixel_value=255.0),
        ToTensorV2(),
    ])
    return train_tf, infer_tf

# ----- Split -----
def stratified_split(df: pd.DataFrame, test_size=0.2, seed=42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "has_pneumo" not in df.columns:
        raise ValueError("Expected 'has_pneumo' in df.")
    tr, va = train_test_split(df, test_size=test_size, stratify=df["has_pneumo"], random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True)

# ----- Sampler -----
def make_weighted_sampler(train_df: pd.DataFrame, seed: int, target_pos_ratio: float = 0.26):
    """
    Build a WeightedRandomSampler that yields approximately `target_pos_ratio`
    of positive images each epoch (with replacement).
    Math:
      Expected pos fraction =
        (w_pos * n_pos) / (w_pos * n_pos + w_neg * n_neg)
      Choose w_pos = r / n_pos, w_neg = (1-r) / n_neg  -> expected fraction = r
    """
    y = train_df["has_pneumo"].values.astype(int)
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    r = float(np.clip(target_pos_ratio, 1e-6, 1-1e-6))
    w_pos = r / n_pos
    w_neg = (1.0 - r) / n_neg
    weights = np.where(y == 1, w_pos, w_neg).astype(np.float64)
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(y),  # keep epoch size stable
        replacement=True,
        generator=g
    )

# ---- Linear schedule for target positive ratio r ----
def linear_anneal_ratio(epoch: int, total_epochs: int, r_start: float, r_end: float) -> float:
    """
    epoch=0 -> r_start, epoch=total_epochs-1 -> r_end (linear).
    r is the target fraction of positives in an epoch.
    """
    if total_epochs <= 1:
        return float(np.clip(r_end, 0.0, 1.0))
    t = float(np.clip(epoch, 0, total_epochs - 1)) / float(total_epochs - 1)
    r = (1.0 - t) * float(r_start) + t * float(r_end)
    return float(np.clip(r, 0.0, 1.0))

class AnnealedSamplerNoReplacement(Sampler):
    """
    No-replacement sampler that tries to realise a target positive
    fraction r for a given epoch_size.
    - labels: 1 for positive, 0 for negative (np.array of ints)
    - epoch_size: how many samples to draw in this epoch
    - r: target fraction of positives in [0,1] (already clamped to feasible range)
    - seed: used for reproducible shuffles
    """
    def __init__(self, labels: np.ndarray, epoch_size: int, r: float, seed: int):
        self.labels = np.asarray(labels, dtype=int)
        self.pos_idx = np.where(self.labels == 1)[0]
        self.neg_idx = np.where(self.labels == 0)[0]
        self.N = int(len(self.labels))
        self.epoch_size = int(min(max(1, epoch_size), self.N))
        self.r = float(np.clip(r, 0.0, 1.0))
        self.seed = int(seed)

        # Computed after building indices (for logging)
        self.realised_pos = 0
        self.realised_neg = 0

    def _build_indices(self):
        rng = np.random.default_rng(self.seed)
        pos = rng.permutation(self.pos_idx)
        neg = rng.permutation(self.neg_idx)

        # First attempt: target counts
        k_pos = int(round(self.r * self.epoch_size))
        k_pos = min(k_pos, len(pos))  # cannot exceed available positives
        k_neg = self.epoch_size - k_pos
        k_neg = min(k_neg, len(neg))  # cannot exceed available negatives

        # If short because one class exhausted, top up from the other class if possible
        chosen_pos = pos[:k_pos]
        chosen_neg = neg[:k_neg]
        chosen = np.concatenate([chosen_pos, chosen_neg], axis=0)

        short = self.epoch_size - len(chosen)
        if short > 0:
            # how many remain in each pool
            rem_pos = pos[k_pos:]
            rem_neg = neg[k_neg:]
            # fill from the larger remaining pool first
            if len(rem_pos) >= len(rem_neg):
                take_pos = min(short, len(rem_pos))
                chosen = np.concatenate([chosen, rem_pos[:take_pos]], axis=0)
                short -= take_pos
                if short > 0 and len(rem_neg) > 0:
                    take_neg = min(short, len(rem_neg))
                    chosen = np.concatenate([chosen, rem_neg[:take_neg]], axis=0)
            else:
                take_neg = min(short, len(rem_neg))
                chosen = np.concatenate([chosen, rem_neg[:take_neg]], axis=0)
                short -= take_neg
                if short > 0 and len(rem_pos) > 0:
                    take_pos = min(short, len(rem_pos))
                    chosen = np.concatenate([chosen, rem_pos[:take_pos]], axis=0)

        rng.shuffle(chosen)
        self.realised_pos = int(np.isin(chosen, self.pos_idx).sum())
        self.realised_neg = int(len(chosen) - self.realised_pos)
        return chosen.tolist()

    def __iter__(self):
        return iter(self._build_indices())

    def __len__(self):
        return self.epoch_size

def make_annealed_sampler_no_replacement(
    train_df: pd.DataFrame,
    epoch: int,
    total_epochs: int,
    r_start: float,
    r_end: float,
    seed: int,
    epoch_size: Optional[int] = None
):
    """
    Build a no-replacement sampler for this epoch with an annealed target r.
    Returns (sampler, r_target, r_used, epoch_size, max_feasible_r).

    Note: without replacement you cannot exceed the feasible maximum:
          max_feasible_r = n_pos / epoch_size
    """
    y = train_df["has_pneumo"].values.astype(int)
    N = int(len(y))
    n_pos = int((y == 1).sum())
    if epoch_size is None:
        epoch_size = N
    epoch_size = int(min(max(1, epoch_size), N))

    r_target = linear_anneal_ratio(epoch, total_epochs, r_start, r_end)
    max_feasible_r = (n_pos / epoch_size) if epoch_size > 0 else 0.0
    r_used = float(min(max(r_target, 0.0), max_feasible_r))  # clamp to feasible

    sampler = AnnealedSamplerNoReplacement(
        labels=y, epoch_size=epoch_size, r=r_used, seed=seed + epoch
    )
    return sampler, float(r_target), float(r_used), int(epoch_size), float(max_feasible_r)

# ----- Data loader -----
def build_dataloaders(train_df, val_df, test_csv, img_dir, mask_dir,
                      train_tf, infer_tf, batch_size: int, num_workers: int, seed: int,
                      wrs_pos_ratio: float = 0.26):
    
    train_ds = PneumoPNGDataset(train_df, img_dir, mask_dir, train_tf, mode="train")
    val_ds = PneumoPNGDataset(val_df, img_dir, mask_dir, infer_tf, mode="eval")
    test_ds = PneumoPNGDataset(test_csv, img_dir, mask_dir, infer_tf, mode="eval")
    
    sampler = make_weighted_sampler(train_df, seed=seed, target_pos_ratio=wrs_pos_ratio)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=False, persistent_workers=False, drop_last=True,
        worker_init_fn=_seed_worker, generator=torch.Generator().manual_seed(seed)
    )
    common = dict(batch_size=batch_size, shuffle=False, num_workers=num_workers,
                  pin_memory=False, persistent_workers=False,
                  worker_init_fn=_seed_worker, generator=torch.Generator().manual_seed(seed))
    val_loader  = DataLoader(val_ds, **common)
    test_loader = DataLoader(test_ds, **common)
    return train_loader, val_loader, test_loader, train_ds

class PneumoDicomDataset(Dataset):
    def __init__(self, file_paths, transform=None, img_size=256):
        """
        file_paths: list of DICOM file paths
        transform: albumentations transform (use infer_tf)
        img_size: resize size
        """
        self.file_paths = file_paths
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        dcm_path = self.file_paths[idx]
        img = _read_dicom_as_uint8(dcm_path)

        if self.transform:
            out = self.transform(image=img)
            x = out["image"].float()
        else:
            x = torch.from_numpy(img).unsqueeze(0).float()
        return x, dcm_path # return image + path (for saving preds later)

def _read_dicom_as_uint8(dcm_path: str) -> np.ndarray:
    """Read a DICOM like the PNG pipeline: VOI LUT, MONOCHROME1 fix, robust scale to uint8."""
    d = pydicom.dcmread(dcm_path, stop_before_pixels=False)

    # Apply windowing from DICOM if available (VOI LUT or WindowCenter/Width)
    try:
        arr = apply_voi_lut(d.pixel_array, d)
    except Exception:
        arr = d.pixel_array

    # Fix MONOCHROME1 (if present, black/white is inverted)
    if getattr(d, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr

    # Robust normalisation -> uint8
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, [1.0, 99.0])
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    arr = np.clip((arr - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return (arr * 255.0).round().astype(np.uint8)

def build_dicom_loader(dcm_dir, infer_tf, batch_size=8, num_workers=0):
    # recursively find .dcm under dcm_dir
    file_paths = sorted(glob(os.path.join(dcm_dir, "**", "*.dcm"), recursive=True)) # sorted for reproducible runs
    dataset = PneumoDicomDataset(file_paths, transform=infer_tf)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=False)
    return loader
