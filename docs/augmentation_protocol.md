# Online Augmentation Protocol

The revised manuscript clarifies the relationship between the overall custom-augmentation probability and the conditional probabilities of individual operations.

## Custom augmentation gate

```text
p_aug = 0.50
```

Conditional on the gate being activated:

| Operation | Conditional probability | Effective marginal probability | Parameters |
|---|---:|---:|---|
| rotation | 0.50 | 0.25 | angle in [-15°, 15°] |
| Gaussian blur | 0.30 | 0.15 | 5x5 kernel, sigma=1.0 |
| Gaussian noise | 0.30 | 0.15 | mean=0, std=0.01 |
| HSV jitter | applied inside gate | 0.50 gate exposure | h=0.015, s=0.7, v=0.4 |

For a stochastic operation `O_i`:

```text
P(O_i) = p_aug * P(O_i | A)
```

where `A` denotes activation of the custom augmentation procedure. The rotation, blur, and noise conditional random variables are sampled independently and may co-occur in one training sample.

Horizontal flip (`p=0.5`) and Mosaic are controlled separately from the custom gate. Mosaic is disabled during the final 50 epochs.

## Reference implementation

`utils/augmentation.py` contains a framework-agnostic bbox-aware reference transform for the custom gate. It accepts BGR images and normalized YOLO labels.

Ultralytics data-pipeline internals vary by version, so users should connect this callable at the image/label transform stage of their local dataset implementation. The training script configures the Ultralytics-native HSV/flip/Mosaic parameters, but does not silently monkey-patch the custom rotation/blur/noise hook.
