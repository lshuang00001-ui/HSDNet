"""Validate HSDNet under the paper-aligned validation settings."""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ultralytics import YOLO
from utils.engine import TCFValidator


def repo_path(value: str) -> str:
    p = Path(value)
    return str(p if p.is_absolute() else REPO_ROOT / p)


def parse_args():
    p = argparse.ArgumentParser(description="Validate HSDNet.")
    p.add_argument("--weights", default="runs/train/hsdnet/weights/best.pt")
    p.add_argument("--data", default="configs/data_example.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--device", default="0")
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--project", default="runs/val")
    p.add_argument("--name", default="hsdnet")
    p.add_argument("--save-json", action="store_true")
    p.add_argument("--tcf", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tau", type=float, default=0.30)
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(repo_path(args.weights))
    validator = partial(TCFValidator, tau=args.tau) if args.tcf else None
    model.val(
        validator=validator,
        data=repo_path(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
        iou=0.70,
        max_det=300,
        project=repo_path(args.project),
        name=args.name,
        save_json=args.save_json,
    )


if __name__ == "__main__":
    main()
