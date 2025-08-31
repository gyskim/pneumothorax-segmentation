# src/metrics.py
import torch
import torch.nn.functional as F

# ----- Differentiable Dice for training -----
def soft_dice(logits, target, eps=1e-6, empty_eps=1e-8):
    p = torch.sigmoid(logits); t = target.float()
    B = p.size(0)
    p = p.view(B, -1); t = t.view(B, -1)
    inter = (p * t).sum(1); p_sum = p.sum(1); t_sum = t.sum(1)
    dice = (2.0 * inter + eps) / (p_sum + t_sum + eps)
    empty_both = (t_sum == 0) & (p_sum <= empty_eps)
    dice = torch.where(empty_both, torch.ones_like(dice), dice)
    return dice.mean()

# ----- Evaluation Dice -----
@torch.no_grad()
def hard_dice(logits, target, thr=0.5, eps=1e-6):
    p = (torch.sigmoid(logits) > thr).float()
    t = (target > 0.5).float()
    inter = (p * t).sum([1,2,3])
    denom = p.sum([1,2,3]) + t.sum([1,2,3]) + eps
    return ((2 * inter + eps) / denom).mean()

# ----- Boundary-aware loss -----
_LAPLACE = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=torch.float32).view(1,1,3,3)
def boundary_loss(logits, target, edge_weight=4.0):
    p = torch.sigmoid(logits); t = target.float()
    k = _LAPLACE.to(logits.device)
    with torch.no_grad():
        t_edge = F.conv2d(t, k, padding=1).abs()
    return ((p - t).abs() * (1.0 + edge_weight * t_edge)).mean()

def bce_with_logits(logits, target, pos_weight=None):
    """
    logits: raw scores from the model (no sigmoid)
    target (t): binary mask in {0,1}
    pos_weight: multiplies positive class loss (tensor on same device)
    """
    t = target.float()
    return F.binary_cross_entropy_with_logits(
        logits, t, pos_weight=pos_weight, reduction="mean"
    )

# ----- Composite loss -----
def bce_dice_boundary_loss(logits, target, pos_weight, 
                           bce_w=0.3, dice_w=0.6, bdry_w=0.1):
    bce  = bce_with_logits(logits, target, pos_weight=pos_weight)
    dice = 1.0 - soft_dice(logits, target)
    bdry = boundary_loss(logits, target)
    total = bce_w*bce + dice_w*dice + bdry_w*bdry
    return total, (bce.detach(), dice.detach(), bdry.detach())

# ----- Image-level accuracy -----
@torch.no_grad()
def presence_accuracy(logits, target, prob_thr=0.5, area_thr_frac=1e-5, min_pixels=8):
    p = (torch.sigmoid(logits) > prob_thr).float()
    t = (target > 0.5).float()
    B, _, H, W = p.shape
    area_thr = max(int(area_thr_frac * H * W), int(min_pixels))
    p_area = p.view(B, -1).sum(1); t_area = t.view(B, -1).sum(1)
    has_pred = (p_area >= area_thr).float(); has_true = (t_area >= area_thr).float()
    return (has_pred == has_true).float().mean()

@torch.no_grad()
def iou_score(logits, target, thr=0.5, eps=1e-6):
    """
    IoU between predicted mask and target.
    logits: raw model outputs (B,1,H,W)
    target: binary mask (B,1,H,W)
    thr (float): probability threshold for turning sigmoid outputs into {0,1}
    eps (float): small value to avoid division by zero
    """
    p = (torch.sigmoid(logits) > thr).float()
    t = (target > 0.5).float()
    inter = (p * t).sum([1, 2, 3])
    union = (p + t).clamp(max=1).sum([1, 2, 3])
    return ((inter + eps) / (union + eps)).mean()