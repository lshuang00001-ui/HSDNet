"""Detect_SEPS head aligned with the revised HSDNet manuscript."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules import DFL
except Exception:
    from ultralytics.nn.modules.block import DFL

from ultralytics.utils.tal import dist2bbox, make_anchors

from .block import SEBlock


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


class Detect_SEPS(nn.Module):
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

    dynamic = False
    export = False
    format = None
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc: int = 80, hidc: int = 256, ch=()) -> None:
        super().__init__()
        self.nc = int(nc)
        self.nl = len(ch)
        self.reg_max = 16
        self.no = self.nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)

        # A_l: scale-specific 1x1 alignment
        self.align = nn.ModuleList(ConvBNReLU(int(c), hidc, k=1, p=0) for c in ch)

        # Phi_shared: two shared 3x3 blocks
        self.shared = nn.Sequential(
            ConvBNReLU(hidc, hidc, k=3),
            ConvBNReLU(hidc, hidc, k=3),
        )

        # Shared SE recalibration, applied independently to each feature map.
        self.se = SEBlock(hidc, reduction=16)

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
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def _forward_level(self, x: torch.Tensor, i: int) -> torch.Tensor:
        f = self.align[i](x)
        f = self.shared(f)
        f = self.se(f)
        cls_f = self.cls_branch(f)
        reg_f = self.reg_branch(f)
        reg = self.scale[i](self.reg_pred(reg_f))
        cls = self.cls_pred(cls_f)
        return torch.cat((reg, cls), dim=1)

    def forward(self, x):
        outputs = [self._forward_level(xi, i) for i, xi in enumerate(x)]
        if self.training:
            return outputs

        shape = outputs[0].shape
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (
                z.transpose(0, 1) for z in make_anchors(outputs, self.stride, 0.5)
            )
            self.shape = shape

        x_cat = torch.cat(
            [xi.view(shape[0], self.no, -1) for xi in outputs], dim=2
        )
        box, cls = x_cat.split((self.reg_max * 4, self.nc), dim=1)
        dbox = self.decode_bboxes(box)
        y = torch.cat((dbox, cls.sigmoid()), dim=1)
        return y if self.export else (y, outputs)

    def decode_bboxes(self, bboxes: torch.Tensor) -> torch.Tensor:
        return (
            dist2bbox(
                self.dfl(bboxes),
                self.anchors.unsqueeze(0),
                xywh=True,
                dim=1,
            )
            * self.strides
        )

    def bias_init(self) -> None:
        """Initialize prediction biases after strides are available."""
        self.reg_pred.bias.data[:] = 1.0
        valid = self.stride[self.stride > 0]
        nominal_stride = float(valid.mean().item()) if valid.numel() else 16.0
        self.cls_pred.bias.data[: self.nc] = math.log(
            5.0 / self.nc / (640.0 / nominal_stride) ** 2
        )


__all__ = ["Detect_SEPS"]
