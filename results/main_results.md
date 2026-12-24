# Main Experimental Results

The authors measured detection accuracy and model complexity on the six-class UAV dataset.

[HSDNet, Electric Power Systems Research, 114803](https://doi.org/10.1016/j.epsr.2026.114803) · Section 4.4.2, Tables 4–5.

## Overall comparison on the self-built dataset

Table 4 reports accuracy metrics as fractions and desktop inference speed in frames per second. Precision and recall are means across six classes at the confidence threshold that maximizes mean F1 for each configuration. HSDNet corresponds to A4+Aug in [Table 6](ablation_results.md), including TCF and custom online augmentation.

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

Table 5 reports AP at IoU 0.5 in percent. The mean of the six columns gives mAP@0.5 after rounding.

| Model | insulator | broken | flashover | hammer | corrode | nest |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n baseline | 92.5 | 78.4 | 80.1 | 90.9 | 74.6 | 92.3 |
| LiteYOLO-ID | 93.0 | 80.6 | 81.6 | 91.1 | 77.2 | 91.3 |
| IDD-YOLO | 93.2 | 82.1 | 83.0 | 91.5 | 79.3 | 91.7 |
| HSDNet | 93.4 | 83.9 | 84.2 | 92.5 | 81.2 | 94.8 |

HSDNet has the highest AP in all six categories shown. Its largest gain over YOLO11n is 6.6 percentage points for `corrode`. The gains for `hammer` and `nest` are 1.6 and 2.5 points, respectively.

## Deployment summary

See [deployment results](deployment_results.md) for the complete system-level statistics.

## Cross-domain summary

See [cross-dataset results](cross_dataset_results.md) for MPID, PLAD, and DatasetNinja/Insulator-Defect Detection comparisons.
