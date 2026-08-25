# Reproduction Guide

## 1. Install environment

```bash
conda env create -f environment.yml
conda activate hsdnet
```

or install `requirements.txt` into an existing Python 3.10 environment.

## 2. Register custom modules

Follow `docs/module_registration.md` before loading `configs/hsdnet.yaml`.

## 3. Prepare the dataset

Use the YOLO directory layout:

```text
dataset/
├── images/train
├── images/val
├── images/test
├── labels/train
├── labels/val
└── labels/test
```

Update `configs/data_example.yaml` with the local root.

## 4. Integrate custom online augmentation

The paper-specific rotation/blur/noise gate is implemented in `utils/augmentation.py`. Connect it to the image/label transform stage of the local Ultralytics training dataset. Horizontal flip, HSV settings, Mosaic, and close-Mosaic are also exposed through the training settings.

See `docs/augmentation_protocol.md`.

## 5. Train

```bash
python scripts/train.py --data configs/data_example.yaml
```

The script sets the revised manuscript's core hyperparameters: 640 input, batch 24, 300 epochs, AdamW, cosine LR, warm-up 3, patience 30, seed 0, deterministic mode, no multi-scale training, no dropout, close-Mosaic 50, and loss gains 7.5/0.5/1.5.

## 6. Validate

```bash
python scripts/val.py \
  --weights runs/train/hsdnet/weights/best.pt \
  --data configs/data_example.yaml
```

The paper validation protocol uses NMS IoU 0.7 and `max_det=300`.

## 7. Run TCF inference

```bash
python scripts/predict.py \
  --weights runs/train/hsdnet/weights/best.pt \
  --source path/to/images \
  --tcf --tau 0.30
```

For A3-style inference without the structural verification rule:

```bash
python scripts/predict.py --source path/to/images --no-tcf
```

## 8. Compare with revised tables

- `results/main_results.md`: self-built model and category-level comparison
- `results/ablation_results.md`: progressive/independent ablations, repeated runs, alpha and TCF sensitivity
- `results/cross_dataset_results.md`: MPID, PLAD, and DatasetNinja/Insulator-Defect Detection
- `results/deployment_results.md`: edge metrics and real-flight observations

## Reproducibility notes

The repository does not include the self-built dataset, pretrained HSDNet checkpoint, or the complete source trees of third-party comparison models. Exact external-comparison reproduction requires the corresponding original model implementations and public dataset releases.
