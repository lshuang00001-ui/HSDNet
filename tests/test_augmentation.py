"""Image/box regression checks and integration with the actual detection dataset."""

from copy import copy

import cv2
import numpy as np
import pytest
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import Mosaic
from ultralytics.data.build import build_dataloader

from utils.augmentation import AugmentationConfig, HSDNetCustomAugmentation
from utils.training import AUGMENTATION_ARGS, build_augmented_dataset


def test_box_conversion_preserves_coordinates_and_input():
    labels = np.array([[3, 0.7, 0.2, 0.3, 0.25], [2, 0.2, 0.5, 0.1, 0.2]], np.float32)
    original = labels.copy()
    aug = HSDNetCustomAugmentation()
    corners = aug._yolo_to_xyxy(labels, 200, 100)
    np.testing.assert_allclose(corners, [[3, 110, 7.5, 170, 32.5], [2, 30, 40, 50, 60]], atol=1e-5)
    np.testing.assert_allclose(aug._xyxy_to_yolo(corners, 200, 100), original, atol=1e-6)
    np.testing.assert_array_equal(labels, original)


def test_rotation_keeps_box_aligned_and_removes_off_canvas_class():
    image = np.zeros((160, 240, 3), np.uint8)
    image[64:96, 48:96] = 255
    labels = np.array([[4, 0.3, 0.5, 0.2, 0.2], [2, 0.02, 0.98, 0.02, 0.02]], np.float32)
    aug = HSDNetCustomAugmentation(AugmentationConfig(rotation_min_deg=15, rotation_max_deg=15), seed=0)
    rotated, boxes = aug._rotate(image, labels)
    assert boxes.shape == (1, 5)
    assert boxes[0, 0] == 4
    x, y, w, h = cv2.boundingRect((rotated[..., 0] > 127).astype(np.uint8))
    np.testing.assert_allclose(boxes[0, 1:] * [240, 160, 240, 160], [x + w / 2, y + h / 2, w, h], atol=1.5)


def test_gate_handles_empty_images_and_replays_with_same_seed():
    image = np.full((32, 32, 3), (100, 80, 20), np.uint8)
    labels = np.empty((0, 5), np.float32)
    closed = HSDNetCustomAugmentation(AugmentationConfig(p_aug=0), seed=3)
    np.testing.assert_array_equal(closed(image, labels)[0], image)
    cfg = AugmentationConfig(p_aug=1, p_rotation=1, p_blur=1, p_noise=1)
    first, boxes = HSDNetCustomAugmentation(cfg, seed=3)(image, labels)
    second, _ = HSDNetCustomAugmentation(cfg, seed=3)(image, labels)
    assert boxes.shape == (0, 5)
    assert not np.array_equal(first, image)
    np.testing.assert_array_equal(first, second)


def test_paper_probabilities_and_cooccurrence(monkeypatch):
    aug = HSDNetCustomAugmentation(seed=0)
    image = np.zeros((4, 4, 3), np.uint8)
    labels = np.empty((0, 5), np.float32)
    # Count decisions without rasterizing thousands of identical frames.
    flags = np.zeros((10000, 4), dtype=bool)

    def mark(column, result):
        flags[i, column] = True
        return result

    monkeypatch.setattr(aug, "_hsv_jitter", lambda img: mark(0, img))
    monkeypatch.setattr(aug, "_rotate", lambda img, boxes: mark(1, (img, boxes)))
    monkeypatch.setattr(aug, "_blur", lambda img: mark(2, img))
    monkeypatch.setattr(aug, "_noise", lambda img: mark(3, img))
    for i in range(len(flags)):
        aug(image, labels)
    np.testing.assert_allclose(flags.mean(axis=0), [0.5, 0.25, 0.15, 0.15], atol=0.015)
    assert not flags[~flags[:, 0]].any()
    assert flags.all(axis=1).any()


@pytest.fixture
def samples(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for i in range(4):
        image = np.full((64, 64, 3), (40, 80, 160), np.uint8)
        assert cv2.imwrite(str(images / f"{i}.png"), image)
        (labels / f"{i}.txt").write_text("0 0.25 0.5 0.25 0.5\n", encoding="utf-8")
    cfg = get_cfg(overrides=dict(AUGMENTATION_ARGS, imgsz=64, seed=2))
    return cfg, str(images), 2, {"names": ["insulator"]}


def test_gate_runs_once_per_sample_and_survives_close_mosaic(samples, monkeypatch):
    calls = []
    original = HSDNetCustomAugmentation.__call__

    def record(self, image, boxes):
        calls.append((self, image.shape))
        return original(self, image, boxes)

    monkeypatch.setattr(HSDNetCustomAugmentation, "__call__", record)
    train = build_augmented_dataset(*samples)
    assert any(isinstance(op, Mosaic) for op in train.transforms.transforms)
    batch = next(iter(build_dataloader(train, batch=2, workers=0, shuffle=False)))
    assert batch["img"].shape == (2, 3, 64, 64)
    assert len(batch["cls"]) == len(batch["bboxes"])
    assert len(calls) == 2
    train.close_mosaic(copy(samples[0]))
    assert not any(isinstance(op, Mosaic) for op in train.transforms.transforms)
    train[0]
    assert calls == [(calls[0][0], (64, 64, 3))] * 3


@pytest.mark.parametrize("mode,custom_aug", [("train", False), ("val", True), ("test", True)])
def test_validation_and_ablation_skip_gate_and_native_jitter(samples, mode, custom_aug):
    cfg, *_ = samples
    cfg.mosaic = 0.0
    cfg.fliplr = 1.0
    dataset = build_augmented_dataset(*samples, mode=mode, custom_aug=custom_aug)
    assert dataset.gate is None
    sample = dataset[0]
    assert torch.equal(sample["img"][:, 0, 0], torch.tensor([160, 80, 40], dtype=torch.uint8))
    # Flipping remains independent of the custom gate and only applies during training.
    x = 0.75 if mode == "train" else 0.25
    torch.testing.assert_close(sample["bboxes"], torch.tensor([[x, 0.5, 0.25, 0.5]]))
