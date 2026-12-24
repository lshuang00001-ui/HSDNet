"""Detection-only data pipeline for HSDNet and Ultralytics 8.3.40."""

import numpy as np
from torch.utils.data import get_worker_info
from ultralytics.data.augment import Compose, Format, LetterBox, Mosaic, RandomFlip, RandomPerspective
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import colorstr

from .augmentation import HSDNetCustomAugmentation


# These are Ultralytics arguments. HSV and rotation belong exclusively to the gate.
AUGMENTATION_ARGS = dict(
    mosaic=1.0,
    close_mosaic=50,
    fliplr=0.5,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    degrees=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    bgr=0.0,
    mixup=0.0,
    copy_paste=0.0,
)


class _OnlineGate:
    """Adapt Ultralytics Instances to normalized [class, x, y, w, h] labels."""

    def __init__(self, seed):
        self.seed = seed
        self.worker_seed = None

    def __call__(self, sample):
        # Initialize inside the worker to avoid duplicating a stored NumPy RNG on fork.
        worker = get_worker_info()
        worker_seed = worker.seed if worker else 0
        if self.worker_seed != worker_seed:
            self.transform = HSDNetCustomAugmentation(seed=[self.seed, worker_seed])
            self.worker_seed = worker_seed

        image = sample["img"]
        h, w = image.shape[:2]
        instances = sample["instances"]
        instances.convert_bbox(format="xywh")
        instances.normalize(w, h)
        boxes = np.concatenate((sample["cls"], instances.bboxes), axis=1)
        sample["img"], boxes = self.transform(image, boxes)
        # Cropping during rotation can remove boxes. Keep class IDs aligned.
        sample["cls"] = boxes[:, :1]
        instances.update(boxes[:, 1:], segments=np.empty((0, 0, 2), dtype=np.float32))
        return sample


class AugmentedDataset(YOLODataset):
    """Apply the online gate to training images for A4+Aug only."""

    def __init__(self, *args, custom_aug=True, task="detect", **kwargs):
        if task != "detect":
            raise ValueError("HSDNet augmentation requires detection labels.")
        self.custom_aug = custom_aug
        self.gate = None
        super().__init__(*args, task=task, **kwargs)

    def build_transforms(self, hyp=None):
        if not self.augment:
            return super().build_transforms(hyp)

        # An explicit pipeline avoids optional Albumentations and a second HSV pass.
        letterbox = LetterBox(new_shape=(self.imgsz, self.imgsz))
        transforms = Compose([])
        if hyp.mosaic and not self.rect:
            transforms.append(Mosaic(self, imgsz=self.imgsz, p=hyp.mosaic))
            # Crop the double-size mosaic to the training shape without random affine jitter.
            transforms.append(RandomPerspective(translate=0.0, scale=0.0, pre_transform=letterbox))
        else:
            transforms.append(letterbox)
        if self.custom_aug:
            # YOLODataset.close_mosaic() rebuilds this pipeline. Keep the RNG stream.
            if self.gate is None:
                self.gate = _OnlineGate(hyp.seed)
            transforms.append(self.gate)
        transforms.append(RandomFlip(p=hyp.fliplr, direction="horizontal"))
        transforms.append(Format(bbox_format="xywh", normalize=True, batch_idx=True, bgr=0.0))
        return transforms


def build_augmented_dataset(cfg, img_path, batch, data, mode="train", rect=False, stride=32, custom_aug=True):
    """Construct the dataset for DetectionTrainer.build_dataset without patching Ultralytics."""
    training = mode == "train"
    return AugmentedDataset(
        img_path=img_path,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=training,
        custom_aug=training and custom_aug,
        hyp=cfg,
        rect=cfg.rect or rect,
        cache=cfg.cache or None,
        single_cls=cfg.single_cls,
        stride=int(stride),
        pad=0.0 if training else 0.5,
        prefix=colorstr(f"{mode}: "),
        task=cfg.task,
        classes=cfg.classes,
        data=data,
        fraction=cfg.fraction if training else 1.0,
    )
