"""CenterNet-style anchor-free detector with keypoint heads (training only: needs torch).

Backbone: torchvision MobileNetV3-Small with ImageNet weights (BSD-3-Clause).
Neck: tiny top-down feature pyramid up to stride 4. Heads: see `targets.py`.
Runtime inference uses the exported ONNX file and never imports this module.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from openfleet.vision.targets import OUTPUT_CHANNELS

SIGMOID_OUTPUTS = ("heat", "kpvis", "kpheat")
_TAPS = {1: 16, 3: 24, 8: 48, 12: 576}  # feature index -> channels (strides 4, 8, 16, 32)


def _separable(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_in, 3, 1, 1, groups=c_in, bias=False),
        nn.BatchNorm2d(c_in),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_in, c_out, 1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class Detector(nn.Module):
    def __init__(self, pretrained: bool = True, width: int = 64) -> None:
        super().__init__()
        weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.mobilenet_v3_small(weights=weights).features
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in _TAPS.values())
        self.smooth = nn.ModuleList(_separable(width, width) for _ in range(len(_TAPS) - 1))
        self.det_stem = _separable(width, width)
        self.kp_stem = nn.Sequential(_separable(width, width), _separable(width, width))
        self.heads = nn.ModuleDict({k: nn.Conv2d(width, c, 1) for k, c in OUTPUT_CHANNELS.items()})
        prior = -math.log((1 - 0.01) / 0.01)
        for name in ("heat", "kpheat"):
            nn.init.constant_(self.heads[name].bias, prior)
            nn.init.normal_(self.heads[name].weight, std=0.001)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = []
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in _TAPS:
                feats.append(x)
        y = self.lateral[-1](feats[-1])
        for level in range(len(feats) - 2, -1, -1):
            lat = self.lateral[level](feats[level])
            y = self.smooth[level](lat + F.interpolate(y, size=lat.shape[-2:], mode="nearest"))
        det, kp = self.det_stem(y), self.kp_stem(y)
        return {k: head(det if k in ("heat", "wh", "off") else kp) for k, head in self.heads.items()}


class ExportWrapper(nn.Module):
    """Tuple outputs in `OUTPUT_CHANNELS` order with the sigmoids baked in."""

    def __init__(self, model: Detector) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.model(x)
        return tuple(torch.sigmoid(out[k]) if k in SIGMOID_OUTPUTS else out[k] for k in OUTPUT_CHANNELS)


def _focal(logits: torch.Tensor, target: torch.Tensor, ignore: torch.Tensor) -> torch.Tensor:
    """Penalty-reduced focal loss of CenterNet."""
    p = torch.sigmoid(logits)
    pos = (target >= 0.999).float()
    neg = (1 - pos) * (1 - ignore * (target < 0.5).float())
    pos_loss = -F.logsigmoid(logits) * (1 - p) ** 2 * pos
    neg_loss = -F.logsigmoid(-logits) * p**2 * (1 - target) ** 4 * neg
    return (pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1)


def _l1(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    weight = weight.expand_as(pred)
    return ((pred - target).abs() * weight).sum() / weight.sum().clamp(min=1)


def detection_loss(out: dict[str, torch.Tensor], tgt: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
    kps_w = tgt["kps_w"].repeat_interleave(2, dim=1)
    parts = {
        "heat": _focal(out["heat"], tgt["heat"], tgt["heat_ignore"]),
        "wh": _l1(out["wh"], tgt["wh"], tgt["reg_w"]),
        "off": _l1(out["off"], tgt["off"], tgt["reg_w"]),
        "kps": _l1(out["kps"], tgt["kps"], kps_w),
        "kpvis": (
            F.binary_cross_entropy_with_logits(out["kpvis"], tgt["kpvis"], reduction="none") * tgt["kpvis_w"]
        ).sum()
        / tgt["kpvis_w"].sum().clamp(min=1),
        "kpheat": _focal(out["kpheat"], tgt["kpheat"], tgt["kpheat_ignore"]),
        "kpoff": _l1(out["kpoff"], tgt["kpoff"], tgt["kpoff_w"]),
    }
    weights = {"heat": 1.0, "wh": 1.0, "off": 1.0, "kps": 0.4, "kpvis": 0.5, "kpheat": 0.7, "kpoff": 1.0}
    total = sum(weights[k] * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}
