"""HSDNet's custom online augmentation gate for detection.

This module is deliberately framework-agnostic. It accepts a BGR uint8 image and
YOLO-normalized labels `[class, x_center, y_center, width, height]` and returns the
augmented image/labels. Horizontal flip and Mosaic are controlled separately by
Ultralytics and are not applied here.

The Ultralytics training adapter lives in utils.training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class AugmentationConfig:
    p_aug: float = 0.50
    p_rotation: float = 0.50
    rotation_min_deg: float = -15.0
    rotation_max_deg: float = 15.0
    p_blur: float = 0.30
    blur_kernel: Tuple[int, int] = (5, 5)
    blur_sigma: float = 1.0
    p_noise: float = 0.30
    noise_mean: float = 0.0
    noise_std: float = 0.01
    hsv_h: float = 0.015
    hsv_s: float = 0.70
    hsv_v: float = 0.40


class HSDNetCustomAugmentation:
    """Apply the paper's gate to an image and its normalized detection boxes."""

    def __init__(self, config: Optional[AugmentationConfig] = None, seed=None):
        self.cfg = config or AugmentationConfig()
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _yolo_to_xyxy(labels: np.ndarray, w: int, h: int) -> np.ndarray:
        if labels.size == 0:
            return labels.reshape(0, 5).astype(np.float32)
        out = labels.astype(np.float32).copy()
        # Read from the input, since column views of out would change during assignment.
        xc, yc, bw, bh = labels[:, 1:].T
        out[:, 1] = (xc - bw / 2) * w
        out[:, 2] = (yc - bh / 2) * h
        out[:, 3] = (xc + bw / 2) * w
        out[:, 4] = (yc + bh / 2) * h
        return out

    @staticmethod
    def _xyxy_to_yolo(labels: np.ndarray, w: int, h: int) -> np.ndarray:
        if labels.size == 0:
            return labels.reshape(0, 5).astype(np.float32)
        out = labels.astype(np.float32).copy()
        x1, y1, x2, y2 = labels[:, 1:].T
        out[:, 1] = ((x1 + x2) / 2) / w
        out[:, 2] = ((y1 + y2) / 2) / h
        out[:, 3] = (x2 - x1) / w
        out[:, 4] = (y2 - y1) / h
        return out

    def _rotate(self, image: np.ndarray, labels: np.ndarray):
        h, w = image.shape[:2]
        angle = float(self.rng.uniform(self.cfg.rotation_min_deg, self.cfg.rotation_max_deg))
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        image = cv2.warpAffine(
            image,
            m,
            (w, h),
            flags=cv2.INTER_LINEAR,
            # Match letterbox padding without creating reflected, unlabeled objects.
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114),
        )

        xyxy = self._yolo_to_xyxy(labels, w, h)
        if xyxy.size == 0:
            return image, labels

        corners = np.stack(
            [
                np.stack([xyxy[:, 1], xyxy[:, 2]], axis=1),
                np.stack([xyxy[:, 3], xyxy[:, 2]], axis=1),
                np.stack([xyxy[:, 3], xyxy[:, 4]], axis=1),
                np.stack([xyxy[:, 1], xyxy[:, 4]], axis=1),
            ],
            axis=1,
        )
        ones = np.ones((*corners.shape[:2], 1), dtype=np.float32)
        homo = np.concatenate([corners.astype(np.float32), ones], axis=2)
        rotated = homo @ m.T
        x = rotated[:, :, 0]
        y = rotated[:, :, 1]
        new = xyxy.copy()
        new[:, 1] = np.clip(x.min(axis=1), 0, w)
        new[:, 2] = np.clip(y.min(axis=1), 0, h)
        new[:, 3] = np.clip(x.max(axis=1), 0, w)
        new[:, 4] = np.clip(y.max(axis=1), 0, h)

        valid = (new[:, 3] > new[:, 1]) & (new[:, 4] > new[:, 2])
        new = new[valid]
        return image, self._xyxy_to_yolo(new, w, h)

    def _hsv_jitter(self, image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hue_shift = self.rng.uniform(-self.cfg.hsv_h, self.cfg.hsv_h) * 180.0
        sat_gain = 1.0 + self.rng.uniform(-self.cfg.hsv_s, self.cfg.hsv_s)
        val_gain = 1.0 + self.rng.uniform(-self.cfg.hsv_v, self.cfg.hsv_v)
        hsv[..., 0] = np.mod(hsv[..., 0] + hue_shift, 180.0)
        hsv[..., 1] = np.clip(hsv[..., 1] * sat_gain, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * val_gain, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def _blur(self, image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, self.cfg.blur_kernel, sigmaX=self.cfg.blur_sigma)

    def _noise(self, image: np.ndarray) -> np.ndarray:
        x = image.astype(np.float32) / 255.0
        noise = self.rng.normal(
            loc=self.cfg.noise_mean,
            scale=self.cfg.noise_std,
            size=x.shape,
        ).astype(np.float32)
        return np.clip((x + noise) * 255.0, 0, 255).astype(np.uint8)

    def __call__(self, image: np.ndarray, labels: np.ndarray):
        labels = np.asarray(labels, dtype=np.float32).reshape(-1, 5)
        if self.rng.random() >= self.cfg.p_aug:
            return image, labels

        if self.rng.random() < self.cfg.p_rotation:
            image, labels = self._rotate(image, labels)

        # Color jitter is applied within the activated custom augmentation procedure.
        image = self._hsv_jitter(image)

        if self.rng.random() < self.cfg.p_blur:
            image = self._blur(image)

        if self.rng.random() < self.cfg.p_noise:
            image = self._noise(image)

        return image, labels


__all__ = ["AugmentationConfig", "HSDNetCustomAugmentation"]
