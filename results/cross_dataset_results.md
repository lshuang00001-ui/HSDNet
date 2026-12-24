# Cross-Dataset Results

The authors evaluated the detectors on MPID, STN PLAD and the Insulator-Defect Detection dataset hosted by Dataset Ninja. All performance metrics are fractions.

[HSDNet, Electric Power Systems Research, 114803](https://doi.org/10.1016/j.epsr.2026.114803) · Section 4.4.5, Tables 11–12.

## HSDNet sample/category results

Table 11 covers insulators on MPID and PLAD and three aligned categories on DatasetNinja. The DatasetNinja summary counts 160 images and 542 instances. Images can contain more than one category, so the class-specific image counts overlap.

| Dataset | Evaluated class | Images | Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|
| MPID | insulator | 501 | 815 | 0.818 | 0.623 | 0.743 | 0.531 |
| PLAD | insulator | 113 | 312 | 0.802 | 0.441 | 0.623 | 0.351 |
| DatasetNinja / Insulator-Defect Detection | insulator | 160 | 187 | 0.964 | 0.989 | 0.986 | 0.836 |
| DatasetNinja / Insulator-Defect Detection | broken | 85 | 130 | 0.590 | 0.623 | 0.539 | 0.211 |
| DatasetNinja / Insulator-Defect Detection | flashover | 80 | 225 | 0.888 | 0.707 | 0.814 | 0.348 |
| DatasetNinja / Insulator-Defect Detection | overall mean | 160 | 542 | 0.814 | 0.773 | 0.780 | 0.465 |

## Multi-model comparison

Table 12 compares six detectors on the same evaluated categories for each dataset.

| Dataset | Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|
| MPID | YOLOv8n | 0.790 | 0.590 | 0.710 | 0.490 |
| MPID | YOLO11n | 0.802 | 0.603 | 0.724 | 0.505 |
| MPID | SCL-YOLOv11 | 0.785 | 0.575 | 0.697 | 0.472 |
| MPID | LiteYOLO-ID | 0.805 | 0.610 | 0.731 | 0.512 |
| MPID | IDD-YOLO | 0.812 | 0.617 | 0.737 | 0.522 |
| MPID | HSDNet | 0.818 | 0.623 | 0.743 | 0.531 |
| PLAD | YOLOv8n | 0.770 | 0.402 | 0.584 | 0.318 |
| PLAD | YOLO11n | 0.781 | 0.415 | 0.596 | 0.329 |
| PLAD | SCL-YOLOv11 | 0.755 | 0.386 | 0.565 | 0.300 |
| PLAD | LiteYOLO-ID | 0.787 | 0.423 | 0.606 | 0.337 |
| PLAD | IDD-YOLO | 0.795 | 0.433 | 0.615 | 0.345 |
| PLAD | HSDNet | 0.802 | 0.441 | 0.623 | 0.351 |
| DatasetNinja | YOLOv8n | 0.788 | 0.742 | 0.746 | 0.431 |
| DatasetNinja | YOLO11n | 0.797 | 0.752 | 0.758 | 0.442 |
| DatasetNinja | SCL-YOLOv11 | 0.775 | 0.725 | 0.732 | 0.415 |
| DatasetNinja | LiteYOLO-ID | 0.803 | 0.761 | 0.766 | 0.451 |
| DatasetNinja | IDD-YOLO | 0.809 | 0.768 | 0.774 | 0.459 |
| DatasetNinja | HSDNet | 0.814 | 0.773 | 0.780 | 0.465 |

HSDNet has the highest mAP@0.5 and mAP@0.5:0.95 among the six models on each dataset. The paper also identifies challenges under domain shift, particularly on PLAD and for the DatasetNinja `broken` category.
