"""Small CPU checks of the detector equations, independent of any dataset."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from ultralytics.nn.modules import Detect

from models.block import SE_SPDConv, SEBlock, SplitOmniFusion
from models.head import Detect_SEPS


def test_space_to_depth_channel_and_offset_order():
    x = torch.arange(48.0).view(1, 2, 4, 6)
    block = SE_SPDConv(2, 3)
    y = block.space_to_depth(x)
    for c in range(2):
        for p in range(2):
            for q in range(2):
                torch.testing.assert_close(y[:, 4 * c + 2 * p + q], x[:, c, p::2, q::2])
    assert block(x).shape == (1, 3, 2, 3)
    with pytest.raises(ValueError, match="even"):
        block(x[..., :-1])


def test_split_residual_uses_projected_features_and_preserves_direct_path():
    block = SplitOmniFusion(8).eval()
    x = torch.randn(2, 8, 4, 6)
    x1, x2 = x.chunk(2, dim=1)
    with torch.no_grad():
        block.context.out_conv[0].weight.zero_()
        nn.init.dirac_(block.integrate.weight)
        block.integrate.bias.zero_()
        q = block.context.in_conv(x1)
        expected = torch.cat([nn.functional.gelu(q), x2], dim=1)
        torch.testing.assert_close(block(x), expected)


def test_head_uses_one_gate_projection_and_returns_raw_logits():
    head = Detect_SEPS(nc=6, hidc=8, ch=(4, 8, 16))
    assert isinstance(head, Detect)
    assert not hasattr(head, "cv2") and not hasattr(head, "cv3")
    assert [type(m) for m in head.gate] == [nn.AdaptiveAvgPool2d, nn.Conv2d, nn.Sigmoid]
    feats = [torch.randn(2, c, h, h) for c, h in [(4, 8), (8, 4), (16, 2)]]
    raw = head(feats)
    assert [t.shape for t in raw] == [(2, 70, h, h) for h in (8, 4, 2)]
    with torch.no_grad():
        head.scale[0].scale.fill_(2.0)
    torch.testing.assert_close(head(feats), raw)


def test_scale_follows_dfl_in_gradients_and_decoded_predictions():
    head = Detect_SEPS(nc=6, hidc=8, ch=(4, 8, 16))
    head.stride = torch.tensor([8.0, 16.0, 32.0])
    sizes = (6, 2, 1)
    factors = (0.5, 1.0, 2.0)
    with torch.no_grad():
        for scale, factor in zip(head.scale, factors):
            scale.scale.fill_(factor)

    # Uniform logits always project to 7.5 regardless of a pre-DFL multiplier.
    raw = [torch.zeros(1, head.no, 1, n) for n in sizes]
    logits = torch.zeros(1, sum(sizes), 64, requires_grad=True)
    distances = head.scaled_distances(logits, raw)
    distances.sum().backward()
    assert torch.count_nonzero(logits.grad) > 0
    for n, scale in zip(sizes, head.scale):
        assert scale.scale.grad.item() == pytest.approx(n * 4 * 7.5)

    decoded = head.eval()._inference(raw)
    for level, stride, factor in zip(decoded.split(sizes, dim=2), head.stride, factors):
        wh = torch.full_like(level[:, 2:4], 15 * factor * stride)
        torch.testing.assert_close(level[:, 2:4], wh)
        torch.testing.assert_close(level[:, 4:], torch.full_like(level[:, 4:], 0.5))


def test_incompatible_legacy_head_fails_explicitly():
    head = Detect_SEPS(nc=6, hidc=8, ch=(4, 8, 16))
    legacy = deepcopy(head)
    del legacy.gate
    legacy.se = SEBlock(8)
    with pytest.raises(RuntimeError, match="legacy HSDNet"):
        deepcopy(legacy)
    with pytest.raises(RuntimeError, match="legacy HSDNet"):
        head.load_state_dict(legacy.state_dict(), strict=False)
