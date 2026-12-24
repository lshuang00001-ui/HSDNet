"""Section 3.4 reductions with YOLO11 task-aligned positive assignment."""

import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist, dist2bbox, make_anchors


class HSDNetLoss(v8DetectionLoss):
    def __init__(self, model):
        super().__init__(model)
        self.head = model.model[-1]

    def __call__(self, preds, batch):
        feats = preds[1] if isinstance(preds, tuple) else preds
        raw = torch.cat([level.flatten(2) for level in feats], dim=2).transpose(1, 2)
        logits, scores = raw.split([4 * self.reg_max, self.nc], dim=-1)
        anchors, strides = make_anchors(feats, self.stride, 0.5)
        # Gamma receives its gradient from CIoU. DFL supervision still uses raw logits.
        distances = self.head.scaled_distances(logits.contiguous(), feats)
        boxes = dist2bbox(distances, anchors, xywh=False)
        bs, positions, _ = scores.shape
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        size = scores.new_tensor(feats[0].shape[-2:]) * self.stride[0]
        targets = self.preprocess(targets.to(self.device), bs, size[[1, 0, 1, 0]])
        labels, gt = targets.split([1, 4], dim=2)
        _, target_boxes, target_scores, positive, _ = self.assigner(
            scores.detach().sigmoid(), (boxes.detach() * strides).to(gt.dtype),
            anchors * strides, labels, gt, gt.sum(-1, keepdim=True).gt(0),
        )
        # N counts prediction sites across the batch, with a sum over classes.
        cls = binary_cross_entropy_with_logits(
            scores.float(), target_scores.float(), reduction="sum"
        ) / (bs * positions)
        if positive.any():
            target_boxes = target_boxes / strides
            iou = bbox_iou(boxes[positive], target_boxes[positive], xywh=False, CIoU=True)
            box = (1.0 - iou).mean()
            target_dist = bbox2dist(anchors, target_boxes, self.reg_max - 1)
            # DFLoss averages four sides per positive. Average over positives here.
            dfl = self.bbox_loss.dfl_loss(
                logits[positive].reshape(-1, self.reg_max), target_dist[positive]
            ).mean()
        else:
            box = distances.float().sum() * 0
            dfl = logits.float().sum() * 0
        components = torch.stack((self.hyp.box * box, self.hyp.cls * cls, self.hyp.dfl * dfl))
        return components.sum() * bs, components.detach()
