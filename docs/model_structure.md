# HSDNet Model Structure

## 1. Overall design

HSDNet consists of a learnable YOLO11n-based detector and a separate inference-stage Target-Constrained Filter (TCF).

The learnable detector introduces three paper-level modules:

1. **SE-SPDConv** (`SE_SPDConv` in Python/YAML)
2. **SplitOmniFusion**
3. **Detect_SEPS**

TCF is deterministic post-processing and does not participate in feature extraction, loss calculation, gradient backpropagation, or parameter updating.

## 2. SE-SPDConv

The revised implementation follows the manuscript sequence:

```text
input X
  -> Space-to-Depth (r=2)
  -> 3x3 convolution
  -> squeeze-and-excitation channel recalibration
  -> output Y
```

The S2D operation rearranges four interleaved spatial subsets into the channel dimension before convolution, preserving values from all sampled locations.

## 3. SplitOmniFusion

SplitOmniFusion divides the channels into a contextual branch and a direct branch:

```text
X
├── alpha*C channels -> OmniKernelLite -> F1
└── (1-alpha)*C      -> identity       -> F2
                 concat(F1, F2)
                       |
                  1x1 integration
                       |
                       Y
```

The revised manuscript uses:

```text
alpha = 0.50
```

`OmniKernelLite` contains a 1x1 projection, identity/1x7/7x1 depthwise spatial mixing, SE-style attention, and a 1x1 output projection with residual activation.

## 4. Detect_SEPS

For feature levels P3, P4, and P5, Detect_SEPS applies:

```text
scale-specific 1x1 alignment
-> shared 3x3 feature enhancement (two blocks)
-> SE recalibration
-> classification branch / regression branch
-> classification logits + DFL regression logits
-> scale-wise regression multiplier
```

The classification and regression pathways are decoupled after the shared enhanced representation. The regression output uses a learnable scale coefficient for each feature level.

## 5. Training objective

The revised manuscript uses the standard YOLO-style detection objective:

```text
L_total = 7.5 * L_box + 0.5 * L_cls + 1.5 * L_dfl
```

`L_box` is CIoU-based, `L_cls` is binary cross-entropy, and `L_dfl` is Distribution Focal Loss. No TCF term is added to the training objective.

## 6. Target-Constrained Filter

After conventional inference and NMS, TCF computes for each constrained defect candidate:

```text
phi(b_d) = max IoU(b_d, b_h)
```

The candidate is retained when:

```text
phi(b_d) >= tau
```

with manuscript default:

```text
tau = 0.30
```

If no valid host prediction exists, the association score is defined as zero. This creates the precision-recall trade-off reported in the paper: TCF suppresses isolated false positives but can reject a true defect when its host is missed.
