"""Train HSDNet with the revised manuscript's core training settings."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def repo_path(value: str) -> str:
    p = Path(value)
    return str(p if p.is_absolute() else Path(__file__).resolve().parents[1] / p)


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
    return p.parse_args()


def main():
    args = parse_args()
    model_yaml = repo_path(args.model)
    data_yaml = repo_path(args.data)

    try:
        model = YOLO(model_yaml)
    except Exception as exc:
        raise RuntimeError(
            "Unable to parse HSDNet YAML. Register SE_SPDConv, SplitOmniFusion, "
            "and Detect_SEPS in Ultralytics first; see docs/module_registration.md."
        ) from exc

    if args.pretrained:
        model.load(args.pretrained)

    model.train(
        data=data_yaml,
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
        close_mosaic=50,
        hsv_h=0.015,
        hsv_s=0.70,
        hsv_v=0.40,
        fliplr=0.50,
        mosaic=1.0,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        iou=0.70,
        max_det=300,
        project=repo_path(args.project),
        name=args.name,
    )


if __name__ == "__main__":
    main()
