# Dataset Description

## Self-built UAV transmission-line dataset

The revised manuscript reports data collected using a DJI M210 UAV equipped with an OLYMPUS 14–42 mm zoom lens. Acquisition covered urban transmission towers and suburban transmission-line corridors under sunny and cloudy conditions, during morning, noon, and evening periods, from 2024-12-01 to 2025-05-30.

Approximately 60 h of inspection video were collected. After removing severe blur, overexposure, missing labels, and frames without valid inspection targets, 4,205 images were retained.

## Classes

```text
0 insulator
1 broken
2 flashover
3 hammer
4 corrode
5 nest
```

## Instance distribution

| Category | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| insulator | 4619 | 1376 | 693 | 6688 |
| broken | 883 | 273 | 130 | 1286 |
| flashover | 1831 | 570 | 219 | 2620 |
| hammer | 2163 | 566 | 409 | 3138 |
| corrode | 1212 | 342 | 216 | 1770 |
| nest | 1129 | 276 | 180 | 1585 |

The train/validation/test image split is 7:2:1. The lower frequency of `broken` and `corrode` relative to regular component classes reflects the class imbalance discussed in the manuscript.

## Annotation format

Use standard YOLO detection labels:

```text
class_id x_center y_center width height
```

Coordinates are normalized to `[0,1]`.

## Data availability

The data that support the findings of the study are available from the corresponding author upon reasonable request, subject to permission from the data owner. The repository therefore contains configuration/statistics and reproduction material, but not the underlying proprietary images.

## External datasets used for cross-domain evaluation

The revised manuscript evaluates HSDNet on:

- MPID (insulator subset used in the reported evaluation);
- PLAD / STN PLAD (insulator subset);
- DatasetNinja-hosted Insulator-Defect Detection data, aligned to `insulator`, `broken`, and `flashover` for the reported experiment.

The original licenses and citation requirements of those datasets must be followed when reproducing the cross-dataset experiments.
