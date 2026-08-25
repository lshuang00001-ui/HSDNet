# HSDNet: UAV Transmission Line Defect Detection via Hierarchical Host–Defect Constraint

[![DOI](https://zenodo.org/badge/1231611053.svg)](https://doi.org/10.5281/zenodo.20066405)

This repository contains the code patches, model configuration, training/inference utilities, experimental summaries, and reproduction notes for the manuscript:

**UAV Transmission Line Defect Detection via Hierarchical Host–Defect Constraint: The HSDNet Framework for Edge Deployment**

HSDNet combines a learnable lightweight detector with an inference-stage domain-knowledge rule. The learnable detector contains **SE-SPDConv**, **SplitOmniFusion**, and **Detect_SEPS**. The **Target-Constrained Filter (TCF)** is a deterministic post-processing module applied after conventional inference and NMS; it is **not** a learnable neural-network component and does not participate in loss calculation or backpropagation.

## Highlights

- SE-SPDConv preserves fine-grained spatial information and applies SE-based channel recalibration.
- SplitOmniFusion uses a partial-channel contextual branch and a direct branch; the manuscript uses `alpha = 0.50`.
- Detect_SEPS uses scale-specific alignment, shared feature enhancement, SE recalibration, decoupled classification/regression, DFL, and scale-wise regression multipliers.
- TCF applies host–defect spatial-consistency verification with `tau = 0.30`.
- Revised experiments include progressive/independent ablation, repeated SE-SPDConv runs, alpha sensitivity, TCF benefit–cost analysis, multi-model cross-dataset tests, Grad-CAM analysis, and sustained edge deployment evaluation.

## Repository structure

```text
HSDNet-main/
├── README.md
├── CITATION.cff
├── CHANGELOG.md
├── LICENSE
├── requirements.txt
├── environment.yml
├── configs/
│   ├── hsdnet.yaml
│   └── data_example.yaml
├── models/
│   ├── __init__.py
│   ├── block.py
│   ├── head.py
│   └── tcf.py
├── utils/
│   └── augmentation.py
├── scripts/
│   ├── train.py
│   ├── val.py
│   └── predict.py
├── docs/
│   ├── model_structure.md
│   ├── module_registration.md
│   ├── dataset_description.md
│   ├── augmentation_protocol.md
│   ├── edge_deployment.md
│   └── reproduction.md
├── results/
│   ├── main_results.md
│   ├── ablation_results.md
│   ├── cross_dataset_results.md
│   └── deployment_results.md
└── tests/
    └── test_tcf.py
```

## Environment

The revised manuscript reports experiments with Python 3.10 and PyTorch 2.5. This repository is designed to be integrated into a compatible Ultralytics YOLO11 codebase.

```bash
pip install -r requirements.txt
```

or

```bash
conda env create -f environment.yml
conda activate hsdnet
```

## Ultralytics integration

This repository intentionally does **not** redistribute the full Ultralytics source tree. The files in `models/` contain the HSDNet-specific custom modules used by the model configuration. They must be registered in a compatible Ultralytics installation before `configs/hsdnet.yaml` can be parsed.

Paper-level and code-level names:

| Paper | Python/YAML |
|---|---|
| SE-SPDConv | `SE_SPDConv` |
| SplitOmniFusion | `SplitOmniFusion` |
| Detect_SEPS | `Detect_SEPS` |
| Target-Constrained Filter | `TargetConstrainedFilter` |

See [`docs/module_registration.md`](docs/module_registration.md) for the required parser/import changes.

## Dataset

The self-built dataset contains six classes:

```text
0 insulator
1 broken
2 flashover
3 hammer
4 corrode
5 nest
```

The manuscript reports 4,205 retained images, with a 7:2:1 train/validation/test split. Detailed instance counts and acquisition conditions are provided in [`docs/dataset_description.md`](docs/dataset_description.md).

The data that support the findings of the study are available from the corresponding author upon reasonable request, subject to permission from the data owner.

## Training protocol

The revised manuscript uses:

```text
input resolution: 640 x 640
batch size: 24
maximum epochs: 300
optimizer: AdamW
cosine learning-rate schedule: enabled
warm-up epochs: 3
early-stopping patience: 30
seed: 0
deterministic training: enabled
multi-scale training: disabled
dropout: 0
close Mosaic: final 50 epochs
loss gains (box/cls/dfl): 7.5 / 0.5 / 1.5
validation NMS IoU: 0.7
maximum detections: 300
```

Run:

```bash
python scripts/train.py --data configs/data_example.yaml
```

The manuscript also uses a custom online augmentation gate for rotation, Gaussian blur, and Gaussian noise. A bbox-aware reference implementation is provided in [`utils/augmentation.py`](utils/augmentation.py), and its probabilities/parameters are documented in [`docs/augmentation_protocol.md`](docs/augmentation_protocol.md). Integration of this custom transform into the Ultralytics data pipeline is version dependent and is therefore documented separately rather than silently monkey-patched by `train.py`.

## Validation

```bash
python scripts/val.py \
  --weights runs/train/hsdnet/weights/best.pt \
  --data configs/data_example.yaml \
  --split val
```

## Inference with TCF

TCF is applied after model prediction/NMS. The default six-class setting uses:

```text
host classes: insulator, hammer
constrained defects: broken, flashover, corrode
unconstrained category: nest
TCF threshold tau: 0.30
```

Run inference with TCF:

```bash
python scripts/predict.py \
  --weights runs/train/hsdnet/weights/best.pt \
  --source path/to/images \
  --tcf
```

Disable TCF for A3-style evaluation:

```bash
python scripts/predict.py --source path/to/images --no-tcf
```

## Main reported results

On the self-built dataset, the revised manuscript reports:

```text
Precision: 92.22%
Recall: 86.04%
mAP@0.5: 88.30%
mAP@0.5:0.95: 57.07%
Params: 2.80 M
FLOPs: 10.5 G
desktop single-model FPS: 198
complete Linux edge-pipeline FPS: ~28
```

The edge deployment evaluation additionally reports 33.7 ms average end-to-end latency, 44.6 ms P95 latency, 1,853 MB peak device memory, 60 min continuous operation, and 63.1 °C peak temperature without thermal throttling.

Detailed tables are provided in [`results/`](results/).

## Reproducibility scope

The repository provides:

- paper-aligned definitions of the three learnable HSDNet modules;
- the deterministic TCF post-processing implementation;
- the paper-aligned model YAML;
- training/validation/inference scripts and hyperparameters;
- the custom augmentation reference implementation;
- self-built dataset organization and category statistics;
- revised experimental tables and deployment protocol.

The repository does not include the proprietary/self-built images, trained model weights, third-party comparison-model source trees, or the full Ultralytics framework.

## Code availability

GitHub: `https://github.com/lshuang00001-ui/HSDNet`

Archived release: `https://doi.org/10.5281/zenodo.20066405`

## Citation

Please cite the manuscript and the archived software release. The manuscript citation can be updated with final journal bibliographic information after publication.

```bibtex
@article{HSDNet2026,
  title  = {UAV Transmission Line Defect Detection via Hierarchical Host--Defect Constraint: The HSDNet Framework for Edge Deployment},
  author = {Li, Min and Li, Shuang and Li, Kailong and Feng, Yutong and Jiang, Zhenzhong and Zhao, Jinlu and Xu, Jining},
  year   = {2026}
}
```

Min Li and Shuang Li contributed equally to this work. Jining Xu is the corresponding author.

## License

The repository is released under the license in [`LICENSE`](LICENSE). Ultralytics and third-party code remain subject to their respective licenses.
