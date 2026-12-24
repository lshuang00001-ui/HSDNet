# Ablation and Sensitivity Results

The original experiments isolate the effects of the learnable modules, TCF and online augmentation. Unless a fixed confidence threshold is specified, precision and recall are averaged over all six classes at the confidence threshold that maximizes mean F1 for each configuration.

[HSDNet, Electric Power Systems Research, 114803](https://doi.org/10.1016/j.epsr.2026.114803) · Sections 4.4.3–4.4.4, Tables 6–10.

## Progressive ablation

Table 6 reports percentages. A0 is YOLO11n. Each row retains the changes from the preceding rows. Only A4+Aug uses the custom online augmentation.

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

Table 7 reports percentages for each module added individually to YOLO11n.

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| YOLO11n baseline | 88.0 | 78.5 | 84.8 | 52.4 |
| Baseline + SE-SPDConv | 88.7 | 79.3 | 85.0 | 52.8 |
| Baseline + SplitOmniFusion | 89.5 | 80.3 | 85.9 | 53.6 |
| Baseline + Detect_SEPS | 89.8 | 80.8 | 86.1 | 54.0 |

## Repeated SE-SPDConv runs

Section 4.4.3 reports mAP@0.5 (%) for three training seeds and the mean ± sample standard deviation.

| Model | Seed 0 | Seed 1 | Seed 2 | Mean ± Std |
|---|---:|---:|---:|---:|
| YOLO11n baseline | 84.80 | 84.67 | 84.92 | 84.80 ± 0.13 |
| Baseline + SE-SPDConv | 85.01 | 85.12 | 84.96 | 85.03 ± 0.08 |

The mean improvement is 0.23 percentage points.

## SplitOmniFusion alpha sensitivity

Table 8 varies the channel split ratio in A3 and reports metrics as fractions.

| alpha | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---:|---:|---:|---:|---:|
| 0.25 | 0.901 | 0.816 | 0.856 | 0.542 |
| 0.40 | 0.908 | 0.824 | 0.862 | 0.551 |
| 0.50 | 0.908 | 0.846 | 0.865 | 0.550 |
| 0.60 | 0.910 | 0.827 | 0.863 | 0.553 |
| 0.75 | 0.904 | 0.818 | 0.858 | 0.546 |

The paper selects `alpha=0.50` for the highest mAP@0.5 (0.865). The highest mAP@0.5:0.95 (0.553) occurs at `alpha=0.60`.

## TCF benefit-cost analysis

Table 9 compares A3 and A4. Overall recall covers the same six categories as Table 6. The last column covers only defects whose corresponding hosts were missed or incorrectly detected. AP and recall are percentages. Defect false positives (FPs) are counts.

| Model | Broken AP | Flashover AP | Defect FPs | Overall Recall | Defect recall under host-missed conditions |
|---|---:|---:|---:|---:|---:|
| A3 (w/o TCF) | 81.2 | 82.0 | 96 | 84.6 | 79.8 |
| A4 (w/ TCF) | 83.4 | 84.1 | 71 | 84.1 | 73.2 |

Defect false positives decrease by approximately 26.0%, while host-missed Recall illustrates the error-propagation risk of hard host–defect filtering.

## TCF threshold sensitivity

Table 10 varies the spatial association threshold `tau`. Precision, recall and AP are percentages. Defect FPs are counts.

| tau | Precision | Recall | Broken AP | Flashover AP | Defect FPs |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 91.4 | 85.6 | 82.3 | 83.0 | 82 |
| 0.2 | 91.8 | 84.9 | 83.0 | 83.6 | 76 |
| 0.3 | 92.2 | 84.1 | 83.4 | 84.1 | 71 |
| 0.4 | 92.5 | 83.1 | 83.1 | 83.7 | 67 |
| 0.5 | 92.8 | 82.0 | 82.7 | 83.2 | 63 |

Both defect AP values peak at the selected default, `tau=0.30`. The optimal confidence threshold drops from 0.4385 for A3 to 0.2134 at `tau=0.1` and 0.2867 at `tau=0.2`. This change lets additional low-confidence predictions count toward recall.

## Fixed-confidence control

Section 4.4.4 also reports a control using the same weights, images and initial detections at a fixed confidence threshold of **0.4385**. At this operating point, recall decreases as filtering becomes stricter.

| TCF setting | Overall recall (%) |
|---|---:|
| A3 without TCF | 84.6 |
| tau = 0.1 | 84.3 |
| tau = 0.2 | 83.8 |
| tau = 0.3 | 83.4 |
| tau = 0.4 | 82.6 |
| tau = 0.5 | 81.4 |
