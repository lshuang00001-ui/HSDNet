# HSDNet: UAV Transmission Line Defect Detection via Hierarchical Host–Defect Constraint

[Article DOI](https://doi.org/10.1016/j.epsr.2026.114803) · [HSDNet v1.2.0](https://github.com/lshuang00001-ui/HSDNet/releases/tag/v1.2.0)

This repository provides a reference implementation and the original experimental results for the article in *Electric Power Systems Research*.

**UAV Transmission Line Defect Detection via Hierarchical Host–Defect Constraint: The HSDNet Framework for Edge Deployment**

HSDNet combines a learnable lightweight detector with an inference-stage domain-knowledge rule. The learnable detector contains **SE-SPDConv**, **SplitOmniFusion**, and **Detect_SEPS**. The **Target-Constrained Filter (TCF)** is a deterministic post-processing module applied after conventional inference and NMS; it is **not** a learnable neural-network component and does not participate in loss calculation or backpropagation.

## Highlights

- SE-SPDConv preserves fine-grained spatial information and applies SE-based channel recalibration.
- SplitOmniFusion uses a partial-channel contextual branch and a direct branch; the manuscript uses `alpha = 0.50`.
- Detect_SEPS uses scale-specific alignment, shared feature enhancement, SE recalibration, decoupled classification/regression, DFL, and scale-wise regression multipliers.
- TCF applies host–defect spatial-consistency verification with `tau = 0.30`.
- Revised experiments include progressive/independent ablation, repeated SE-SPDConv runs, alpha sensitivity, TCF benefit–cost analysis, multi-model cross-dataset tests, Grad-CAM analysis, and sustained edge deployment evaluation.

## Using this revision

Start with the [reproduction guide](docs/reproduction.md). This revision follows the mathematical definitions where text and diagrams differ. It changes the model and training pipeline after the archived v1.1.0 release. Use that release with legacy checkpoints.

The [article](https://doi.org/10.1016/j.epsr.2026.114803) is the source of record for the original experiments. The [profiling notes](docs/module_registration.md#profiling) describe a separate check of this code revision.

## Environment

The revised manuscript reports experiments with Python 3.10 and PyTorch 2.5. This repository is designed to be integrated into a compatible Ultralytics YOLO11 codebase.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

or

```bash
conda env create -f environment.yml
conda activate hsdnet
```

## Ultralytics integration

Use the local [HSDNet builder](models/hsdnet.py) with Ultralytics 8.3.40. The training script constructs the custom layers directly. No changes to the installed framework are required.

Paper-level and code-level names:

| Paper | Python/YAML |
|---|---|
| SE-SPDConv | `SE_SPDConv` |
| SplitOmniFusion | `SplitOmniFusion` |
| Detect_SEPS | `Detect_SEPS` |
| Target-Constrained Filter | `TargetConstrainedFilter` |

See [`docs/module_registration.md`](docs/module_registration.md) for graph construction, width scaling and profiling details.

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

The [online augmentation gate](docs/augmentation_protocol.md) is enabled by default. Use `--no-custom-aug` for training without the gate. The training script keeps TCF out of optimization and checkpoint selection. Run standalone validation to score post-filter predictions.

## Validation

```bash
python scripts/val.py \
  --weights runs/train/hsdnet/weights/best.pt \
  --data configs/data_example.yaml \
  --split val --tcf --tau 0.30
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

Disable TCF for detector-only predictions:

```bash
python scripts/predict.py --source path/to/images --no-tcf
```

## Original experimental results

The authors evaluated the full HSDNet pipeline (A4+Aug) on the six-class UAV dataset. [Table 4](results/main_results.md) gives the following measurements for 640 × 640 inputs.

| Model | Layers | Parameters | GFLOPs | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| HSDNet | 235 | 2.80 M | 10.5 | 92.22% | 86.04% | 88.30% | 57.07% |

[Table 3](results/deployment_results.md) covers two timing scopes. The Windows workstation measured **198 FPS** for model inference. The complete Linux onboard pipeline sustained **approximately 28 FPS**, including preprocessing, inference, NMS, TCF and result caching.

Over 60 minutes of continuous operation, the edge device reached a peak temperature of 63.1 °C and peak memory use of 1,853 MB. Mean end-to-end latency was 33.7 ms and P95 latency was 44.6 ms.

See the [ablation and sensitivity experiments](results/ablation_results.md) and [cross-dataset evaluation](results/cross_dataset_results.md) for the remaining comparisons.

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

This release is [HSDNet v1.2.0](https://github.com/lshuang00001-ui/HSDNet/releases/tag/v1.2.0). The [earlier v1.1.0 archive](https://doi.org/10.5281/zenodo.22093047) remains available for legacy checkpoints.

## Citation

Please cite the article and identify the software revision used for your work.

```bibtex
@article{HSDNet2026,
  title  = {UAV Transmission Line Defect Detection via Hierarchical Host--Defect Constraint: The HSDNet Framework for Edge Deployment},
  author = {Li, Min and Li, Shuang and Li, Kailong and Feng, Yutong and Jiang, Zhenzhong and Zhao, Jinlu and Xu, Jining},
  journal = {Electric Power Systems Research},
  doi = {10.1016/j.epsr.2026.114803},
  note = {Article 114803}
}
```

Min Li and Shuang Li contributed equally to this work. The article lists Shuang Li and Jining Xu as corresponding authors.

## License

The repository is released under the license in [`LICENSE`](LICENSE). Ultralytics and third-party code remain subject to their respective licenses.
