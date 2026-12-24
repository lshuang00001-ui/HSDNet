"""Detect_SEPS head aligned with the revised HSDNet manuscript."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from ultralytics.nn.modules import DFL, Detect
from ultralytics.utils.tal import make_anchors

_LEGACY_ERROR = (
    "Incompatible legacy HSDNet checkpoint: the S2D order, residual, SE gate and "
    "regression scaling changed. Retrain the current model or use the original code."
)


class ConvBNReLU(nn.Module):
    """Convolution + BatchNorm + ReLU used in the paper-level Detect_SEPS diagram."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        p: int | None = None,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Scale(nn.Module):
    """Learnable scale-wise multiplier for bounding-box regression."""

    def __init__(self, value: float = 1.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(value), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class Detect_SEPS(Detect):
    """Shared Enhanced Prediction and Scale-Adaptive Detection Head.

    The head follows the revised manuscript:
      - scale-specific 1x1 alignment;
      - shared two-block 3x3 feature enhancement;
      - shared SE channel recalibration applied per feature level;
      - decoupled classification/regression subnetworks;
      - DFL regression refinement;
      - an independent learnable regression multiplier for each pyramid level.

    During training the module returns the raw per-level tensors expected by a
    YOLO-style detection loss. During inference it decodes DFL boxes using the
    anchors/strides maintained by the Ultralytics model builder.
    """

    def __init__(self, nc: int = 80, hidc: int = 256, ch=()) -> None:
        # Detect provides stride setup in DetectionModel and box decoding, but
        # its per-level cv2/cv3 predictors would duplicate our shared branches.
        nn.Module.__init__(self)
        self.nc = int(nc)
        self.nl = len(ch)
        self.reg_max = 16
        self.no = self.nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)

        # A_l: scale-specific 1x1 alignment
        self.align = nn.ModuleList(nn.Conv2d(c, hidc, 1) for c in ch)

        # Phi_shared: two shared 3x3 blocks
        self.shared = nn.Sequential(
            ConvBNReLU(hidc, hidc, k=3),
            ConvBNReLU(hidc, hidc, k=3),
        )

        # Shared SE recalibration, applied independently to each feature map.
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(hidc, hidc, 1), nn.Sigmoid()
        )

        # Task-specific shared subnetworks.
        self.cls_branch = nn.Sequential(
            ConvBNReLU(hidc, hidc, k=3),
            ConvBNReLU(hidc, hidc, k=3),
        )
        self.reg_branch = nn.Sequential(
            ConvBNReLU(hidc, hidc, k=3),
            ConvBNReLU(hidc, hidc, k=3),
        )

        self.reg_pred = nn.Conv2d(hidc, 4 * self.reg_max, 1)
        self.cls_pred = nn.Conv2d(hidc, self.nc, 1)
        self.scale = nn.ModuleList(Scale(1.0) for _ in ch)
        self.dfl = DFL(self.reg_max)

    def __setstate__(self, state):
        # Ultralytics checkpoints can contain pickled modules, bypassing __init__.
        super().__setstate__(state)
        if not hasattr(self, "gate"):
            raise RuntimeError(_LEGACY_ERROR)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "se.fc1.weight" in state_dict:
            raise RuntimeError(_LEGACY_ERROR)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _forward_level(self, x: torch.Tensor, i: int) -> torch.Tensor:
        f = self.align[i](x)
        f = self.shared(f)
        f = f * self.gate(f)
        cls_f = self.cls_branch(f)
        reg_f = self.reg_branch(f)
        reg = self.reg_pred(reg_f)
        cls = self.cls_pred(cls_f)
        return torch.cat((reg, cls), dim=1)

    def scaled_distances(self, pred_dist: torch.Tensor, feats) -> torch.Tensor:
        """Project raw [B, anchors, 4*bins] logits to scaled [B, anchors, 4] distances."""
        distances = self.dfl(pred_dist.transpose(1, 2)).transpose(1, 2)
        sizes = [f.shape[-2] * f.shape[-1] for f in feats]
        levels = distances.split(sizes, dim=1)
        return torch.cat([scale(d) for scale, d in zip(self.scale, levels)], dim=1)

    def forward(self, x):
        if len(x) != self.nl:
            raise ValueError(f"Detect_SEPS expected {self.nl} levels, got {len(x)}.")
        outputs = [self._forward_level(xi, i) for i, xi in enumerate(x)]
        if self.training:
            return outputs

        y = self._inference(outputs)
        return y if self.export else (y, outputs)

    def _inference(self, outputs):
        shape = tuple(level.shape[-2:] for level in outputs)
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (
                z.transpose(0, 1) for z in make_anchors(outputs, self.stride, 0.5)
            )
            self.shape = shape

        x_cat = torch.cat([xi.flatten(2) for xi in outputs], dim=2)
        box, cls = x_cat.split((self.reg_max * 4, self.nc), dim=1)
        distances = self.scaled_distances(box.transpose(1, 2), outputs)
        dbox = self.decode_bboxes(distances.transpose(1, 2), self.anchors.unsqueeze(0))
        return torch.cat((dbox * self.strides, cls.sigmoid()), dim=1)

    def bias_init(self) -> None:
        """Initialize prediction biases after strides are available."""
        self.reg_pred.bias.data[:] = 1.0
        valid = self.stride[self.stride > 0]
        nominal_stride = float(valid.mean().item()) if valid.numel() else 16.0
        self.cls_pred.bias.data[: self.nc] = math.log(
            5.0 / self.nc / (640.0 / nominal_stride) ** 2
        )


__all__ = ["Detect_SEPS"]
