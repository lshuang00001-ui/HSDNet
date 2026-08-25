import torch

from models.tcf import TargetConstrainedFilter


def test_tcf_keeps_overlapping_defect_and_unconstrained_target():
    # x1,y1,x2,y2,conf,cls
    det = torch.tensor(
        [
            [0, 0, 100, 100, 0.9, 0],   # host: insulator
            [10, 10, 50, 50, 0.8, 1],   # broken, IoU=0.16 -> rejected at tau=.3
            [0, 0, 80, 80, 0.8, 2],     # flashover, IoU=.64 -> retained
            [200, 200, 240, 240, 0.7, 5],# nest, unconstrained -> retained
        ],
        dtype=torch.float32,
    )
    tcf = TargetConstrainedFilter(tau=0.3, host_class_ids=(0,), defect_class_ids=(1, 2))
    out, stats = tcf.filter_detections(det, return_stats=True)
    assert out.shape[0] == 3
    assert stats.defects == 2
    assert stats.removed_defects == 1


def test_tcf_rejects_constrained_defect_when_host_missing():
    det = torch.tensor([[10, 10, 50, 50, 0.8, 1]], dtype=torch.float32)
    tcf = TargetConstrainedFilter(tau=0.3, host_class_ids=(0,), defect_class_ids=(1,))
    out = tcf.filter_detections(det)
    assert out.shape[0] == 0
