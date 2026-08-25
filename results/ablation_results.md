# Ablation and Sensitivity Results

## Progressive ablation

| Number | Model variant | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|
| A0 | Baseline | 88.00 | 78.50 | 84.80 | 52.40 |
| A1 | A0 + SE-SPDConv | 88.70 | 79.30 | 85.01 | 52.80 |
| A2 | A1 + SplitOmniFusion | 88.70 | 81.20 | 85.80 | 53.70 |
| A3 | A2 + Detect_SEPS | 90.80 | 84.60 | 86.50 | 55.00 |
| A4 | A3 + TCF | 92.20 | 84.10 | 87.00 | 55.80 |
| A4+Aug | A4 + Online Aug. | 92.22 | 86.04 | 88.30 | 57.07 |

TCF increases Precision from 90.80% to 92.20% while Recall decreases from 84.60% to 84.10%, consistent with its precision-oriented structural filtering.

## Independent learnable-module ablation

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| YOLO11n baseline | 88.0 | 78.5 | 84.8 | 52.4 |
| Baseline + SE-SPDConv | 88.7 | 79.3 | 85.0 | 52.8 |
| Baseline + SplitOmniFusion | 89.5 | 80.3 | 85.9 | 53.6 |
| Baseline + Detect_SEPS | 89.8 | 80.8 | 86.1 | 54.0 |

## Repeated SE-SPDConv runs

| Model | Seed 0 | Seed 1 | Seed 2 | Mean ± Std |
|---|---:|---:|---:|---:|
| YOLO11n baseline | 84.80 | 84.67 | 84.92 | 84.80 ± 0.13 |
| Baseline + SE-SPDConv | 85.01 | 85.12 | 84.96 | 85.03 ± 0.08 |

The mean improvement is 0.23 percentage points.

## SplitOmniFusion alpha sensitivity

| alpha | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---:|---:|---:|---:|---:|
| 0.25 | 0.901 | 0.816 | 0.856 | 0.542 |
| 0.40 | 0.908 | 0.824 | 0.862 | 0.551 |
| 0.50 | 0.912 | 0.831 | 0.865 | 0.556 |
| 0.60 | 0.910 | 0.827 | 0.863 | 0.553 |
| 0.75 | 0.904 | 0.818 | 0.858 | 0.546 |

The manuscript therefore uses `alpha=0.50`.

## TCF benefit-cost analysis

| Model | Broken AP | Flashover AP | Defect FPs | Defect Recall | Recall under host-missed conditions |
|---|---:|---:|---:|---:|---:|
| A3 (w/o TCF) | 81.2 | 82.0 | 96 | 84.6 | 79.8 |
| A4 (w/ TCF) | 83.4 | 84.1 | 71 | 84.1 | 73.2 |

Defect false positives decrease by approximately 26.0%, while host-missed Recall illustrates the error-propagation risk of hard host–defect filtering.

## TCF threshold sensitivity

| tau | Precision | Recall | Broken AP | Flashover AP | Defect FPs |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 91.4 | 85.6 | 82.3 | 83.0 | 82 |
| 0.2 | 91.8 | 84.9 | 83.0 | 83.6 | 76 |
| 0.3 | 92.2 | 84.1 | 83.4 | 84.1 | 71 |
| 0.4 | 92.5 | 83.1 | 83.1 | 83.7 | 67 |
| 0.5 | 92.8 | 82.0 | 82.7 | 83.2 | 63 |

The selected default is `tau=0.30`.
