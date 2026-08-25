"""Run HSDNet inference with optional Target-Constrained Filter post-processing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ultralytics import YOLO
from models.tcf import TargetConstrainedFilter


def repo_path(value: str) -> str:
    p = Path(value)
    return str(p if p.is_absolute() else REPO_ROOT / p)


def parse_ids(text: str):
    text = text.strip()
    return tuple(int(v.strip()) for v in text.split(",") if v.strip())


def parse_args():
    p = argparse.ArgumentParser(description="Run HSDNet inference.")
    p.add_argument("--weights", default="runs/train/hsdnet/weights/best.pt")
    p.add_argument("--source", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.70)
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--project", default="runs/predict")
    p.add_argument("--name", default="hsdnet_tcf")
    p.add_argument("--save", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tcf", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tau", type=float, default=0.30)
    p.add_argument("--host-ids", default="0,3")
    p.add_argument("--defect-ids", default="1,2,4")
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(repo_path(args.weights))
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        save=False,
        verbose=True,
    )

    stats = None
    if args.tcf:
        tcf = TargetConstrainedFilter(
            tau=args.tau,
            host_class_ids=parse_ids(args.host_ids),
            defect_class_ids=parse_ids(args.defect_ids),
        )
        results, stats = tcf.filter_results(results, return_stats=True)

    out_dir = Path(repo_path(args.project)) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.save:
        for i, result in enumerate(results):
            src = Path(str(getattr(result, "path", f"frame_{i:06d}.jpg")))
            suffix = src.suffix if src.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"} else ".jpg"
            result.save(filename=str(out_dir / f"{src.stem}_{i:06d}{suffix}"))

    if stats is not None:
        payload = [s.__dict__ for s in stats]
        (out_dir / "tcf_stats.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        removed = sum(s.removed_defects for s in stats)
        total_defects = sum(s.defects for s in stats)
        print(f"TCF removed {removed}/{total_defects} constrained defect predictions at tau={args.tau:.2f}.")


if __name__ == "__main__":
    main()
