# src/infer_utils.py
from pathlib import Path
import json
import torch
import torch.nn.functional as F
import numpy as np

from .config import Config as cfg
from .utils import load_checkpoint
from .model import build_model

def _get_attr(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)

def _guess_arch_from_keys(state_dict) -> str | None:
    ks = list(state_dict.keys())
    # TXV DenseNet encoder uses db1/db2/... and tr1/tr2/... blocks
    if any(k.startswith("enc.db") or k.startswith("enc.tr") for k in ks):
        return "txv_unet"
    # ResNet encoders use l1/l2/l3/l4 blocks
    if any(k.startswith("enc.l1") or k.startswith("enc.l2") for k in ks):
        return "resnet34_unet"
    return None

def load_best_model(ckpt_path: str, device: torch.device, arch: str | None = None):
    """
    Load model architecture from the checkpoint if possible (state['cfg'].model),
    else guess from the state_dict keys, else fall back to current cfg.model.
    Optional `arch` overrides everything.
    """
    state = load_checkpoint(ckpt_path, map_location=device)
    state_dict = state["model"]

    # 1) priority: explicit override
    trained_arch = (arch or "").lower().strip() or None

    # 2) else: try to read saved cfg in the checkpoint
    if trained_arch is None:
        saved_cfg = state.get("cfg", None)
        trained_arch = _get_attr(saved_cfg, "model", None)
        if isinstance(trained_arch, str):
            trained_arch = trained_arch.lower()

    # 3) else: guess from keys
    if trained_arch is None:
        trained_arch = _guess_arch_from_keys(state_dict)

    # 4) else: final fallback to runtime cfg
    if trained_arch is None:
        trained_arch = str(cfg.model).lower()

    # Pull other options from saved cfg if available, else runtime cfg
    saved_cfg = state.get("cfg", None)
    use_pretrain = bool(_get_attr(saved_cfg, "use_pretrain", cfg.use_pretrain))
    safe_decoder = bool(_get_attr(saved_cfg, "safe_decoder", cfg.safe_decoder))
    out_channels = int(_get_attr(saved_cfg, "out_channels", cfg.out_channels))
    in_channels  = int(_get_attr(saved_cfg, "in_channels",  cfg.in_channels))

    # Build the correct model
    model = build_model({
        "model": trained_arch,
        "use_pretrain": use_pretrain,
        "safe_decoder": safe_decoder,
        "out_channels": out_channels,
        "in_channels": in_channels,
    })
    print(f"[load_best_model] arch='{trained_arch}' "
          f"(saved_cfg={'yes' if saved_cfg is not None else 'no'}) | "
          f"out_ch={out_channels} in_ch={in_channels} safe_decoder={safe_decoder}")

    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model

def pick_threshold(run_dir: str | Path, fallback: float = 0.5) -> float:
    run_dir = Path(run_dir)
    metrics_path = run_dir / "best_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            meta = json.load(f)
        for k in ("best_val_best_thr", "last_val_best_thr"):
            t = meta.get(k, None)
            if isinstance(t, (int, float)):
                return float(t)
    return float(fallback)

@torch.no_grad()
def binarise_logits(logits: torch.Tensor, thr: float) -> torch.Tensor:
    """
    logits: [B,1,H,W] unnormalised outputs from the model
    returns: byte mask [B,1,H,W] in {0,1}
    """
    return (torch.sigmoid(logits) > thr).to(torch.uint8)

@torch.no_grad()
def upsample_to(x: torch.Tensor, size_hw: tuple[int,int]) -> torch.Tensor:
    """
    x: [B,1,h,w] tensor
    size_hw: (H, W) to upsample to
    returns: [B,1,H,W]
    """
    return F.interpolate(x.float(), size=size_hw, mode="bilinear", align_corners=False)

def rle_encode(mask_2d: np.ndarray) -> str:
    """
    Kaggle RLE in column-major (Fortran) order.
    Returns "-1" for empty masks.
    """
    m = np.asarray(mask_2d, dtype=np.uint8)
    if m.ndim != 2:
        raise ValueError("rle_encode expects a 2D array of shape (H, W).")

    # Flatten in column-major order (Fortran); equivalent to transpose+flatten but clearer
    pixels = m.flatten(order='F')

    # Early exit for empty mask
    if pixels.sum() == 0:
        return "-1"

    # Pad with zeros at both ends so that transitions are captured at boundaries
    pixels = np.concatenate([[0], pixels, [0]])

    # Find change points; runs will be pairs: start positions and lengths
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1  # 1-based indexing
    runs[1::2] = runs[1::2] - runs[::2]                # lengths = end - start

    return " ".join(map(str, runs))