# src/model.py
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchxrayvision as xrv
from torchvision.models import resnet34, ResNet34_Weights

# ----- TorchXRayVision(TXV) weights loading -----
@contextlib.contextmanager
def allow_full_pickle_for_txv():
    orig = torch.load
    def patched(*args, **kwargs):
        kwargs["weights_only"] = False
        return orig(*args, **kwargs)
    torch.load = patched
    try:
        yield
    finally:
        torch.load = orig

# ----- TXV DenseNet121 encoder -----
class TXV_DenseNet121_Encoder(nn.Module):
    def __init__(self, use_pretrained=True):
        super().__init__()
        w = "densenet121-res224-all" if use_pretrained else None
        base = xrv.models.DenseNet(weights=w)
        self.stem = nn.Sequential(base.features.conv0, base.features.norm0, base.features.relu0)
        self.pool0 = base.features.pool0
        self.db1 = base.features.denseblock1; self.tr1 = base.features.transition1
        self.db2 = base.features.denseblock2; self.tr2 = base.features.transition2
        self.db3 = base.features.denseblock3; self.tr3 = base.features.transition3
        self.db4 = base.features.denseblock4
        self.out_channels = [64, 256, 512, 1024, 1024]

    def forward(self, x):
        expected_in = self.stem[0].weight.shape[1] # TXV DenseNet uses 1-channel by default
        if x.shape[1] != expected_in:
            if expected_in == 1 and x.shape[1] == 3:
                x = x.mean(dim=1, keepdim=True)
            elif expected_in == 3 and x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            else:
                raise RuntimeError(f"Cannot adapt from {x.shape[1]}→{expected_in} channels.")
        x0 = self.stem(x)
        x1 = self.pool0(x0)
        x1 = self.db1(x1); x1t = self.tr1(x1)
        x2 = self.db2(x1t); x2t = self.tr2(x2)
        x3 = self.db3(x2t); x3t = self.tr3(x3)
        x4 = self.db4(x3t)
        return x0, x1, x2, x3, x4

# ----- UNet decoder -----
class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, 2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(0.2), # regularisation
        )

    def forward(self, x, skip):
        x = self.up(x)
        dh, dw = skip.shape[-2] - x.shape[-2], skip.shape[-1] - x.shape[-1]
        if dh or dw:
            x = F.pad(x, [dw//2, dw - dw//2, dh//2, dh - dh//2])
        return self.conv(torch.cat([x, skip], dim=1))

# ----- U-Net with TorchXRayVision encoder -----
class UNetTXV(nn.Module):
    def __init__(self, use_pretrained=True, safe_decoder=True, out_channels=1):
        super().__init__()
        self.enc = TXV_DenseNet121_Encoder(use_pretrained=use_pretrained)
        ch = self.enc.out_channels
        c4 = 384 if safe_decoder else 512
        c3 = 192 if safe_decoder else 256
        c2 = 96 if safe_decoder else 128
        c1 = 64
        self.center = nn.Sequential(
            nn.Conv2d(ch[4], ch[4], 3, padding=1, bias=False),
            nn.BatchNorm2d(ch[4]), nn.ReLU(inplace=True),
        )
        self.up4 = UpBlock(ch[4], ch[3], c4)
        self.up3 = UpBlock(c4, ch[2], c3)
        self.up2 = UpBlock(c3, ch[1], c2)
        self.up1 = UpBlock(c2, ch[0], c1)
        self.head = nn.Conv2d(c1, out_channels, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        s0, s1, s2, s3, s4 = self.enc(x)
        x = self.center(s4)
        x = self.up4(x, s3)
        x = self.up3(x, s2)
        x = self.up2(x, s1)
        x = self.up1(x, s0)
        logits = self.head(x)
        return F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)

# ----- ImageNet ResNet34 encoder -----
class ResNet34Encoder(nn.Module):
    def __init__(self, pretrained=True, in_ch=1):
        super().__init__()
        w = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        m = resnet34(weights=w)

        # adapt first conv to 1-channel by averaging RGB weights
        if in_ch == 1 and m.conv1.weight.shape[1] == 3:
            w3 = m.conv1.weight.data
            m.conv1 = nn.Conv2d(1, m.conv1.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                m.conv1.weight.copy_(w3.mean(1, keepdim=True))

        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)
        self.pool = m.maxpool
        self.l1, self.l2, self.l3, self.l4 = m.layer1, m.layer2, m.layer3, m.layer4
        self.out_channels = [64, 64, 128, 256, 512]

    def forward(self, x):
        x0 = self.stem(x)          # 64
        x1 = self.pool(x0)         # 64
        x1 = self.l1(x1)           # 64
        x2 = self.l2(x1)           # 128
        x3 = self.l3(x2)           # 256
        x4 = self.l4(x3)           # 512
        return x0, x1, x2, x3, x4

# ----- U-Net with ResNet34 encoder -----
class UNetResNet34(nn.Module):
    def __init__(self, pretrained=True, safe_decoder=True, out_channels=1, in_ch=1):
        super().__init__()
        self.enc = ResNet34Encoder(pretrained=pretrained, in_ch=in_ch)
        ch = self.enc.out_channels
        c4 = 384 if safe_decoder else 512
        c3 = 192 if safe_decoder else 256
        c2 = 96  if safe_decoder else 128
        c1 = 64

        self.center = nn.Sequential(
            nn.Conv2d(ch[4], ch[4], 3, padding=1, bias=False),
            nn.BatchNorm2d(ch[4]), nn.ReLU(inplace=True),
        )
        self.up4 = UpBlock(ch[4], ch[3], c4)
        self.up3 = UpBlock(c4,    ch[2], c3)
        self.up2 = UpBlock(c3,    ch[1], c2)
        self.up1 = UpBlock(c2,    ch[0], c1)
        self.head = nn.Conv2d(c1, out_channels, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        s0, s1, s2, s3, s4 = self.enc(x)
        x = self.center(s4)
        x = self.up4(x, s3)
        x = self.up3(x, s2)
        x = self.up2(x, s1)
        x = self.up1(x, s0)
        logits = self.head(x)
        return F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)

        
# ----- Factory that returns a UNet model -----
def build_model(cfg):
    # helper that reads from dict OR object/class attributes
    def get_cfg(key, default=None):
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return getattr(cfg, key, default)

    name = str(get_cfg("model")).lower()
    if name == "txv_unet":
        try:
            with allow_full_pickle_for_txv():
                return UNetTXV(
                    use_pretrained=bool(get_cfg("use_pretrain", True)),
                    safe_decoder=bool(get_cfg("safe_decoder", True)),
                    out_channels=int(get_cfg("out_channels", 1)),
                )
        except Exception:
            # Fall back to random init if weights not available
            return UNetTXV(
                use_pretrained=False,
                safe_decoder=bool(get_cfg("safe_decoder", True)),
                out_channels=int(get_cfg("out_channels", 1)),
            )
    elif name == "resnet34_unet":
        return UNetResNet34(
            pretrained=bool(get_cfg("use_pretrain", True)),
            safe_decoder=bool(get_cfg("safe_decoder", True)),
            out_channels=int(get_cfg("out_channels", 1)),
            in_ch=int(get_cfg("in_channels", 1)),
        )
    raise ValueError(f"Unknown model: {name}")
