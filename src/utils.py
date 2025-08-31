# src/utils.py
import os, random, json, time
from pathlib import Path
import numpy as np
import torch

def seed_everything(seed: int = 42):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

class SimpleLogger:
    def __init__(self, out_dir: str):
        self.out_dir = Path(out_dir)
        ensure_dir(self.out_dir)
        self.log_path = self.out_dir / "log.jsonl"
    def log(self, **kw):
        kw["ts"] = time.time()
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(kw) + "\n")

def save_checkpoint(state: dict, path: str):
    ensure_dir(Path(path).parent)
    torch.save(state, path)

def load_checkpoint(path: str, map_location=None):
    import torch
    try:
        # Try default (PyTorch 2.6+: weights_only=True)
        return torch.load(path, map_location=map_location)
    except Exception as e:
        # 1) Allowlist your Config class (safe if you trust the file)
        try:
            from torch.serialization import add_safe_globals  # PyTorch 2.6+
            from src.config import Config
            add_safe_globals([Config])
            return torch.load(path, map_location=map_location)
        except Exception:
            # 2) Final fallback: explicitly disable weights_only
            try:
                return torch.load(path, map_location=map_location, weights_only=False)
            except TypeError:
                # Older PyTorch that doesn't accept weights_only kwarg
                return torch.load(path, map_location=map_location)

def lr_string(opt):
    if len(opt.param_groups) == 1:
        return f"{opt.param_groups[0]['lr']:.2e}"
    return "/".join(f"{pg['lr']:.2e}" for pg in opt.param_groups)

@torch.no_grad()
def estimate_foreground_fraction(ds, max_items=600):
    n = min(len(ds), max_items)
    pos = 0.0; tot = 0
    for i in range(n):
        _, y = ds[i]
        y = (y > 0).float()
        pos += y.sum().item()
        tot += y.numel()
    return pos / max(tot, 1)