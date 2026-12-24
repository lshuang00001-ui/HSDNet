# Online augmentation for HSDNet

The training script enables the A4+Aug gate by default. Pass `--no-custom-aug` to remove the gate for ablations while keeping the same Mosaic schedule and horizontal flip. Validation and test images bypass all stochastic transforms.

## Training schedule

The pipeline in [utils/training.py](../utils/training.py) uses a detection-only subclass of Ultralytics 8.3.40's `YOLODataset`. Each training sample passes through these stages.

1. **Mosaic or letterboxing.** Mosaic is enabled during the main training stage. In the default 300-epoch run, Ultralytics calls `close_mosaic` before epoch 251. The final 50 scheduled epochs use letterboxing and retain the custom gate and horizontal flip. This schedule follows the configured epoch count, so early stopping can shorten or skip the final stage.
2. **Custom augmentation.** For A4+Aug, the gate opens with probability 0.50 per training image after the Mosaic crop or letterboxing. The gate samples rotation, blur and noise independently when open. HSV jitter runs on every open gate. Several operations can affect one sample.
3. **Horizontal flip and formatting.** A horizontal flip is sampled independently with probability 0.50. The pipeline converts BGR images and normalized boxes to training tensors.

| Operation in execution order | Probability given an open gate | Probability per sample | Settings |
|---|---:|---:|---|
| Rotation | 0.50 | 0.25 | Uniform angle from −15° to +15° |
| HSV jitter | 1.00 | 0.50 | Hue 0.015, saturation 0.70, value 0.40 |
| Gaussian blur | 0.30 | 0.15 | 5 × 5 kernel, standard deviation 1.0 |
| Gaussian noise | 0.30 | 0.15 | Mean 0, standard deviation 0.01 on pixels scaled to [0, 1] |

These probabilities and parameters follow Sections 4.1–4.2 of the paper. The implementation uses the repository's Mosaic probability of 1.0 during the main stage. Other implementation choices include applying the gate once per assembled image, rotating about the image center with gray padding, and using separate seeded NumPy streams for data-loader workers. Keep the seed, worker count and library versions fixed when comparing runs.

## Image and annotation handling

[utils/augmentation.py](../utils/augmentation.py) operates on uint8 BGR images and normalized YOLO rows `[class, x_center, y_center, width, height]`. Rotation transforms all four corners, clips the resulting enclosing boxes to the image, and drops empty boxes together with their class IDs. Augmented samples are generated in memory. No extra training images or labels are written to the dataset.

The Ultralytics arguments `hsv_h`, `hsv_s`, `hsv_v` and `degrees` are zero because the custom gate handles those operations. The dataset excludes the optional Albumentations stage, MixUp, copy-paste, vertical flips and additional random affine or channel changes. The Mosaic crop uses the Ultralytics geometry transform with all random affine gains set to zero.

Run `python -m pytest tests/test_augmentation.py` to check box conversion, rotation, gate behavior, Mosaic closure and validation on synthetic images.
