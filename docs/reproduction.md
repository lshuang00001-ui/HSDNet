# Running HSDNet

## Environment

Run commands in the repository root with Python 3.10 and PyTorch 2.5.1. Use an isolated environment and install the PyTorch build appropriate for the machine. The pinned Ultralytics version is part of this implementation. The paper specifies PyTorch 2.5 without an exact Ultralytics revision.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Alternatively use `conda env create -f environment.yml` and `conda activate hsdnet` for the CUDA environment. The tests use synthetic inputs and consistency checks across the original experimental tables. CPU checks also ran under Python 3.12. Use only trusted checkpoints with this PyTorch version.

## Data

Set an absolute dataset root in [configs/data_example.yaml](../configs/data_example.yaml). Each of images/ and labels/ should have train/, val/ and test/ subdirectories containing matching image and YOLO text filenames. Preserve the six class IDs in the example. See [dataset notes](dataset_description.md). The original images, split lists and HSDNet weights are not distributed.

## Training

```bash
python scripts/train.py --data configs/data_example.yaml --name full
python scripts/train.py --data configs/data_example.yaml --no-custom-aug --name no_aug
```

The training script initializes compatible layers from yolo11n.pt. Set `--pretrained ""` for a random initialization. For a CPU run add `--device cpu`. The first run may download Ultralytics assets. The script uses [the local builder](module_registration.md) and the [online augmentation pipeline](augmentation_protocol.md). Built-in validation during training scores the learnable detector before TCF. The standalone commands below apply the requested post-processing to the selected checkpoint. TCF never changes the training objective.

## Evaluation

Use separate output names for each protocol. Select validation or test images explicitly. To compare A3 and A4, use the same checkpoint trained without the custom gate.

```bash
python scripts/val.py --weights runs/train/no_aug/weights/best.pt --split test --no-tcf --name A3
python scripts/val.py --weights runs/train/no_aug/weights/best.pt --split test --tcf --tau 0.30 --name A4
python scripts/val.py --weights runs/train/full/weights/best.pt --split test --tcf --tau 0.30 --name full
```

Validation applies NMS with IoU 0.70 and at most 300 predictions per image. TCF then filters predictions before computing metrics. The default validation split is val. For a threshold sweep, repeat the A4 command at 0.10, 0.20, 0.30, 0.40 and 0.50. The ordinary precision and recall metrics use the framework's mean-F1 operating point. The fixed-confidence control reported in Section 4.4.4 is a separate analysis.

## Prediction

```bash
python scripts/predict.py --weights runs/train/full/weights/best.pt --source path/to/images --tcf --tau 0.30
```

The script writes annotated images and tcf_stats.json under runs/predict/hsdnet_tcf. Use `--no-tcf` for raw post-NMS results. The CLI confidence threshold for inference and the host–defect IoU threshold are different parameters.

## Scope

The [results directory](../results/) contains the authors’ measurements from the original experiments. Use these as the reference when comparing new runs. Model profiling for the current implementation is documented [separately](module_registration.md#profiling). Public-dataset replication also needs the label mappings, splits and source checkpoints. The original edge system and the third-party comparison models are outside this package.
