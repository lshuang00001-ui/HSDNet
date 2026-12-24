"""End-to-end checks with synthetic data. No pretrained weights or UAV images required."""

import torch
from ultralytics.cfg import get_cfg

from models.hsdnet import HSDNet
from utils.engine import TCFValidator


def test_training_and_inference():
    torch.manual_seed(0)
    model = HSDNet()
    model.args = get_cfg()
    assert model.stride.tolist() == [8, 16, 32]
    x = torch.rand(2, 3, 128, 160)
    batch = {
        "img": x,
        "batch_idx": torch.tensor([0, 1]),
        "cls": torch.tensor([1, 2]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.8, 0.8], [0.4, 0.4, 0.3, 0.3]]),
    }
    loss, components = model(batch)
    assert torch.isfinite(loss) and (components > 0).all()
    loss.backward()
    gradients = [level.scale.grad for level in model.model[-1].scale]
    assert all(torch.isfinite(g) for g in gradients)
    assert any(g.abs() > 0 for g in gradients)
    with torch.no_grad():
        pred, _ = model.eval()(x)
        assert pred.shape == (2, 10, 16*20 + 8*10 + 4*5)
        assert pred.isfinite().all()


def test_empty_targets_use_classification_only():
    model = HSDNet()
    model.args = get_cfg()
    loss, components = model({
        "img": torch.rand(2, 3, 64, 64),
        "batch_idx": torch.empty(0),
        "cls": torch.empty(0),
        "bboxes": torch.empty(0, 4),
    })
    assert torch.isfinite(loss)
    assert components[0] == components[2] == 0 and components[1] > 0


def test_validator_filters_after_nms(tmp_path):
    validator = TCFValidator(save_dir=tmp_path, args={"iou": 0.7, "max_det": 300, "conf": 0.01})
    validator.names = ["insulator", "broken", "flashover", "hammer", "corrode", "nest"]
    # A duplicate host, an ineligible small defect, a defect right at tau and a nest.
    pred = torch.zeros(1, 10, 5)
    pred[0, :4] = torch.tensor([
        [50, 50, 100, 100], [50, 50, 100, 100], [50, 50, 20, 20],
        [50, 50, 30, 100], [300, 300, 20, 20],
    ]).T
    for j, label in enumerate((0, 0, 1, 2, 5)):
        pred[0, label + 4, j] = 0.95 - j * 0.1
    result = validator.postprocess(pred)[0]
    assert result[:, 5].tolist() == [0, 2, 5]
