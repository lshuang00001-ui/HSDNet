"""HSDNet feature modules aligned with the revised manuscript."""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules import Conv
except Exception:  # compatibility with some Ultralytics layouts
    from ultralytics.nn.modules.conv import Conv


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel recalibration."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.pool(x)
        w = self.fc1(w)
        w = self.relu(w)
        w = self.fc2(w)
        w = self.sigmoid(w)
        return x * w


class SE_SPDConv(nn.Module):
    """SE-SPDConv: S2D rearrangement -> 3x3 Conv -> SE recalibration.

    Paper-level name: SE-SPDConv
    Code/YAML name: SE_SPDConv
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        dimension: int = 1,
        reduction: int = 16,
    ) -> None:
        super().__init__()
        self.dimension = dimension  # retained for compatibility with earlier configs
        self.conv = Conv(c1 * 4, c2, k=3, s=1)
        self.se = SEBlock(c2, reduction=reduction)

    @staticmethod
    def space_to_depth(x: torch.Tensor) -> torch.Tensor:
        """Rearrange four interleaved spatial subsets into the channel dimension."""
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError(
                "SE_SPDConv requires even feature-map height and width for r=2 S2D."
            )
        return torch.cat(
            (
                x[..., ::2, ::2],
                x[..., 1::2, ::2],
                x[..., ::2, 1::2],
                x[..., 1::2, 1::2],
            ),
            dim=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.space_to_depth(x)
        x = self.conv(x)
        return self.se(x)


class OmniKernelLite(nn.Module):
    """Lightweight directional contextual branch used by SplitOmniFusion.

    The module follows the revised manuscript description:
      1x1 projection -> identity + 1x7 DWConv + 7x1 DWConv -> SE-style
      attention -> 1x1 output projection -> residual GELU.
    """

    def __init__(self, dim: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(1, dim // reduction)

        self.in_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.dw_17 = nn.Conv2d(
            dim, dim, kernel_size=(1, 7), padding=(0, 3), groups=dim, bias=True
        )
        self.dw_71 = nn.Conv2d(
            dim, dim, kernel_size=(7, 1), padding=(3, 0), groups=dim, bias=True
        )
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1, bias=True),
            nn.Sigmoid(),
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        q = self.in_conv(x)
        mixed = q + self.dw_17(q) + self.dw_71(q)
        mixed = mixed * self.attn(mixed)
        out = self.out_conv(mixed)
        return self.act(out + residual)


class SplitOmniFusion(nn.Module):
    """Partial-channel multi-scale contextual fusion.

    Args:
        dim: Input/output channel count.
        alpha: Fraction of channels assigned to the contextual branch.
            The revised manuscript uses alpha=0.50.
        reduction: SE-style attention reduction ratio inside OmniKernelLite.
    """

    def __init__(self, dim: int, alpha: float = 0.50, reduction: int = 4) -> None:
        super().__init__()
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha must satisfy 0 < alpha < 1.")

        self.dim = int(dim)
        self.alpha = float(alpha)
        contextual = int(round(self.dim * self.alpha))
        contextual = min(max(1, contextual), self.dim - 1)
        self.contextual_channels = contextual
        self.direct_channels = self.dim - contextual

        self.context = OmniKernelLite(self.contextual_channels, reduction=reduction)
        self.integrate = Conv(self.dim, self.dim, k=1, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.dim:
            raise ValueError(
                f"SplitOmniFusion expected {self.dim} channels, got {x.shape[1]}."
            )
        x1, x2 = torch.split(
            x, [self.contextual_channels, self.direct_channels], dim=1
        )
        f1 = self.context(x1)
        fused = torch.cat((f1, x2), dim=1)
        return self.integrate(fused)


__all__ = ["SEBlock", "SE_SPDConv", "OmniKernelLite", "SplitOmniFusion"]
