"""Target-Constrained Filter (TCF) for HSDNet.

TCF is an inference-stage deterministic post-processing rule. It is applied
*after* conventional detector inference/NMS and does not participate in
feature extraction, loss calculation, backpropagation, or parameter updating.

For each constrained defect candidate b_d, the paper defines
    phi(b_d) = max IoU(b_d, b_h)
over valid host predictions. The defect is retained when phi(b_d) >= tau.
If no valid host is predicted, phi is defined as zero.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple, Union

import torch

TensorLike = Union[torch.Tensor, Sequence[Sequence[float]]]


@dataclass(frozen=True)
class TCFStats:
    """Summary statistics for one TCF filtering operation."""

    total: int
    hosts: int
    defects: int
    removed_defects: int
    kept: int


class TargetConstrainedFilter:
    """Host–defect spatial-consistency filter.

    Defaults follow the revised six-class manuscript configuration:
      0 insulator  -> host/component
      1 broken     -> constrained defect
      2 flashover  -> constrained defect
      3 hammer     -> host/component (vibration-damper-type component)
      4 corrode    -> constrained defect
      5 nest       -> unconstrained because the tower body is not annotated

    The host/defect grouping is configurable for other datasets.
    """

    def __init__(
        self,
        tau: float = 0.30,
        host_class_ids: Sequence[int] = (0, 3),
        defect_class_ids: Sequence[int] = (1, 2, 4),
        host_class_names: Sequence[str] = ("insulator", "hammer"),
        defect_class_names: Sequence[str] = ("broken", "flashover", "corrode"),
        filter_when_no_host: bool = True,
        class_col: int = 5,
    ) -> None:
        if not 0.0 <= float(tau) <= 1.0:
            raise ValueError("tau must be in [0, 1] for IoU-based TCF.")
        self.tau = float(tau)
        self.host_class_ids = tuple(int(i) for i in host_class_ids)
        self.defect_class_ids = tuple(int(i) for i in defect_class_ids)
        self.host_class_names = tuple(self._norm_name(n) for n in host_class_names)
        self.defect_class_names = tuple(self._norm_name(n) for n in defect_class_names)
        self.filter_when_no_host = bool(filter_when_no_host)
        self.class_col = int(class_col)

    @staticmethod
    def _norm_name(name: str) -> str:
        return str(name).strip().lower().replace("-", "_").replace(" ", "_")

    @staticmethod
    def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """Pairwise IoU for xyxy boxes."""
        if boxes1.numel() == 0 or boxes2.numel() == 0:
            return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

        boxes1 = boxes1.float()
        boxes2 = boxes2.float()
        area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (
            boxes1[:, 3] - boxes1[:, 1]
        ).clamp(min=0)
        area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (
            boxes2[:, 3] - boxes2[:, 1]
        ).clamp(min=0)

        lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
        rb = torch.minimum(boxes1[:, None, 2:4], boxes2[None, :, 2:4])
        wh = (rb - lt).clamp(min=0)
        inter = wh[..., 0] * wh[..., 1]
        union = area1[:, None] + area2[None, :] - inter
        return inter / union.clamp(min=1e-6)

    def _ids_from_names(
        self,
        names: Optional[Union[Dict[int, str], Sequence[str]]],
        target_names: Sequence[str],
        fallback_ids: Sequence[int],
    ) -> Tuple[int, ...]:
        if names is None:
            return tuple(fallback_ids)
        items = names.items() if isinstance(names, dict) else enumerate(names)
        target = {self._norm_name(n) for n in target_names}
        matched = [int(i) for i, n in items if self._norm_name(n) in target]
        return tuple(matched) if matched else tuple(fallback_ids)

    def resolve_class_ids(
        self,
        names: Optional[Union[Dict[int, str], Sequence[str]]] = None,
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        return (
            self._ids_from_names(names, self.host_class_names, self.host_class_ids),
            self._ids_from_names(names, self.defect_class_names, self.defect_class_ids),
        )

    def filter_detections(
        self,
        detections: TensorLike,
        names: Optional[Union[Dict[int, str], Sequence[str]]] = None,
        return_stats: bool = False,
    ):
        """Filter an [N, >=6] tensor in `[x1,y1,x2,y2,conf,cls,...]` form."""
        det = torch.as_tensor(detections)
        if det.ndim != 2:
            raise ValueError("detections must have shape [N, >=6].")
        if det.shape[1] <= max(3, self.class_col):
            raise ValueError("detections do not contain the requested class column.")

        if det.shape[0] == 0:
            st = TCFStats(0, 0, 0, 0, 0)
            return (det, st) if return_stats else det

        host_ids, defect_ids = self.resolve_class_ids(names)
        cls = det[:, self.class_col].long()
        device = det.device

        host_mask = torch.zeros_like(cls, dtype=torch.bool)
        defect_mask = torch.zeros_like(cls, dtype=torch.bool)
        if host_ids:
            host_mask = torch.isin(cls, torch.tensor(host_ids, device=device))
        if defect_ids:
            defect_mask = torch.isin(cls, torch.tensor(defect_ids, device=device))

        keep = torch.ones(det.shape[0], dtype=torch.bool, device=device)
        host_count = int(host_mask.sum().item())
        defect_count = int(defect_mask.sum().item())
        removed = 0

        if defect_count:
            defect_idx = torch.nonzero(defect_mask, as_tuple=False).flatten()
            if host_count == 0:
                if self.filter_when_no_host:
                    keep[defect_idx] = False
                    removed = defect_count
            else:
                scores = self.box_iou(det[defect_mask, :4], det[host_mask, :4])
                phi = scores.max(dim=1).values if scores.numel() else scores.new_zeros(defect_count)
                valid = phi >= self.tau
                keep[defect_idx] = valid
                removed = int((~valid).sum().item())

        filtered = det[keep]
        st = TCFStats(
            total=int(det.shape[0]),
            hosts=host_count,
            defects=defect_count,
            removed_defects=removed,
            kept=int(filtered.shape[0]),
        )
        return (filtered, st) if return_stats else filtered

    def filter_result(self, result, return_stats: bool = False):
        """Return a shallow-copied Ultralytics Results object with filtered boxes."""
        if not hasattr(result, "boxes") or result.boxes is None:
            st = TCFStats(0, 0, 0, 0, 0)
            return (result, st) if return_stats else result

        data = result.boxes.data
        filtered, st = self.filter_detections(
            data, names=getattr(result, "names", None), return_stats=True
        )
        out = copy.copy(result)
        if hasattr(out, "update"):
            out.update(boxes=filtered)
        else:
            from ultralytics.engine.results import Boxes

            out.boxes = Boxes(filtered, result.orig_shape)
        return (out, st) if return_stats else out

    def filter_results(self, results, return_stats: bool = False):
        """Apply TCF to one result or a list/tuple of results."""
        if isinstance(results, (list, tuple)):
            filtered, stats = [], []
            for result in results:
                fr, st = self.filter_result(result, return_stats=True)
                filtered.append(fr)
                stats.append(st)
            return (filtered, stats) if return_stats else filtered

        fr, st = self.filter_result(results, return_stats=True)
        return (fr, st) if return_stats else fr

    __call__ = filter_results


__all__ = ["TCFStats", "TargetConstrainedFilter"]
