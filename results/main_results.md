# Main Experimental Results

These tables mirror the revised manuscript.

## Overall comparison on the self-built dataset

| Model | Layers | Params/M | FLOPs/G | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 168 | 3.00 | 8.1 | 0.898 | 0.798 | 0.854 | 0.530 | 224 |
| YOLO11n | 238 | 2.58 | 6.3 | 0.880 | 0.785 | 0.848 | 0.524 | 384 |
| SCL-YOLOv11 | 277 | 1.70 | 4.3 | 0.858 | 0.771 | 0.818 | 0.449 | 322 |
| LiteYOLO-ID | 260 | 3.71 | 8.7 | 0.905 | 0.810 | 0.858 | 0.525 | 245 |
| IDD-YOLO | 223 | 2.85 | 5.1 | 0.910 | 0.825 | 0.868 | 0.538 | 283 |
| HSDNet | 235 | 2.80 | 10.5 | 0.9222 | 0.8604 | 0.883 | 0.5707 | 198 |

Relative to YOLO11n, HSDNet improves Precision by 4.22 percentage points, Recall by 7.54 points, mAP@0.5 by 3.50 points, and mAP@0.5:0.95 by 4.67 points.

## Category-wise AP

| Model | insulator | broken | flashover | hammer | corrode | nest |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n baseline | 92.5 | 78.4 | 80.1 | 86.2 | 74.6 | 87.0 |
| LiteYOLO-ID | 93.0 | 80.6 | 81.6 | 87.1 | 77.2 | 87.6 |
| IDD-YOLO | 93.2 | 82.1 | 83.0 | 87.7 | 79.3 | 88.3 |
| HSDNet | 93.4 | 83.9 | 84.2 | 88.1 | 81.2 | 88.1 |

HSDNet is highest on five of six categories; IDD-YOLO is slightly higher on `nest`.

## Deployment summary

See `deployment_results.md` for the complete system-level statistics.

## Cross-domain summary

See `cross_dataset_results.md` for MPID, PLAD, and DatasetNinja/Insulator-Defect Detection comparisons.
