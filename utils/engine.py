"""Training and standalone evaluation with Ultralytics 8.3.40."""

from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils.torch_utils import de_parallel

from models.hsdnet import HSDNet
from models.tcf import TargetConstrainedFilter
from .training import build_augmented_dataset


class HSDNetTrainer(DetectionTrainer):
    custom_aug = True

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = HSDNet(cfg, nc=self.data["nc"], verbose=verbose)
        if weights is not None:
            model.load(weights)
        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        stride = max(32, int(de_parallel(self.model).stride.max()))
        return build_augmented_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=mode == "val",
            stride=stride, custom_aug=self.custom_aug,
        )


class NoCustomAugTrainer(HSDNetTrainer):
    custom_aug = False


class TCFValidator(DetectionValidator):
    """Evaluate the post-NMS predictions actually retained by the filter."""

    def __init__(self, *args, tau=0.30, **kwargs):
        super().__init__(*args, **kwargs)
        self.tcf = TargetConstrainedFilter(tau=tau)

    def postprocess(self, preds):
        after_nms = super().postprocess(preds)
        return [self.tcf.filter_detections(det, names=self.names) for det in after_nms]
