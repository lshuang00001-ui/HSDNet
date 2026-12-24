"""Train HSDNet with the revised manuscript's core training settings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.engine import HSDNetTrainer, NoCustomAugTrainer
from utils.training import AUGMENTATION_ARGS


def repo_path(value: str) -> str:
    p = Path(value)
    return str(p if p.is_absolute() else REPO_ROOT / p)


def parse_args():
    p = argparse.ArgumentParser(description="Train HSDNet.")
    p.add_argument("--model", default="configs/hsdnet.yaml")
    p.add_argument("--data", default="configs/data_example.yaml")
    p.add_argument("--pretrained", default="yolo11n.pt", help="Set empty string to disable partial pretrained loading.")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--optimizer", default="AdamW")
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--project", default="runs/train")
    p.add_argument("--name", default="hsdnet")
    p.add_argument("--custom-aug", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main():
    args = parse_args()
    trainer = HSDNetTrainer if args.custom_aug else NoCustomAugTrainer
    overrides = dict(
        model=repo_path(args.model),
        data=repo_path(args.data),
        pretrained=args.pretrained or False,
        plots=args.plots,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        optimizer=args.optimizer,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        cos_lr=True,
        warmup_epochs=3.0,
        multi_scale=False,
        dropout=0.0,
        **dict(AUGMENTATION_ARGS, close_mosaic=min(50, args.epochs)),
        box=7.5,
        cls=0.5,
        dfl=1.5,
        iou=0.70,
        max_det=300,
        project=repo_path(args.project),
        name=args.name,
    )
    trainer(overrides=overrides).train()


if __name__ == "__main__":
    main()
