# HSDNet model structure

The [local model builder](../models/hsdnet.py) combines the YOLO11n graph with three learnable modules. The equations in Sections 3.1–3.5 of the paper determine the operations below where a diagram is ambiguous. The implementation treats the SE-SPDConv convolution, the final SplitOmniFusion projection and the head's level alignment as plain convolutions. Normalization and activation are explicit in the other blocks.

## SE-SPDConv · Section 3.1

For downsampling factor 2, [`SE_SPDConv`](../models/block.py) uses `pixel_unshuffle` with this zero-based index order for each input channel. Both spatial dimensions must be even.

```text
X_s2d[b, 4*c + 2*p + q, i, j] = X[b, c, 2*i + p, 2*j + q]    p,q ∈ {0,1}
U = Conv3x3(X_s2d)
s = sigmoid(W2(ReLU(W1(GAP(U)))))
Y = s ⊙ U
```

The implementation uses a stride of 1 and padding of 1 for the 3×3 convolution. The two SE projections use a reduction ratio of 16 and at least one hidden channel.

## SplitOmniFusion · Section 3.2

`SplitOmniFusion` assigns the first fraction α of the input channels to `OmniKernelLite` and keeps the remainder on an identity path. The default α is 0.50. Fractional channel counts round to the nearest integer with at least one channel per branch.

```text
X1, X2 = split_channels(X)
Q = GELU(BN(Conv1x1(X1)))
M = Q + DWConv1x7(Q) + DWConv7x1(Q)
a = sigmoid(W2(GELU(W1(GAP(M)))))
F1 = GELU(BN(Conv1x1(a ⊙ M)) + Q)
Y = Conv1x1(concat_channels(F1, X2))
```

The residual carries the projected feature Q. The horizontal and vertical depthwise convolutions use height–width padding of (0, 3) and (3, 0), respectively. The two attention projections use a reduction ratio of 4. The final integration preserves the channel count for this graph.

## Detect_SEPS · Section 3.3

[`Detect_SEPS`](../models/head.py) subclasses Ultralytics `Detect` and uses custom predictors. P3, P4 and P5 each have an independent 1×1 alignment convolution. Two shared 3×3 convolution–BN–ReLU blocks produce the feature F at each level. The head uses a single 1×1 gate projection after global average pooling.

```text
F_hat = F ⊙ sigmoid(Conv1x1(GAP(F)))
R = Conv1x1_reg(reg_branch(F_hat))
C = Conv1x1_cls(cls_branch(F_hat))
distances = gamma[level] * DFL_projection(R)
```

Each task branch has two 3×3 convolution–BN–ReLU blocks shared across levels. Training returns one raw tensor per level with shape `[B, 4*16 + nc, H, W]`, regression logits first. The decoder flattens each spatial grid, joins the levels in P3–P5 order, and computes a 16-bin softmax expectation for each box side. It scales those distances, decodes the boxes with the anchors and strides, and appends the sigmoid class probabilities. In evaluation mode the head returns decoded predictions and raw outputs. Export mode returns only decoded predictions.

## Training objective · Section 3.4

```text
L_total = 7.5 * L_box + 0.5 * L_cls + 1.5 * L_dfl
```

[`HSDNetLoss`](../models/loss.py) and inference both call `head.scaled_distances`. Each level starts with a learnable scalar γ of 1. The CIoU box loss backpropagates through the scaled distances to γ and the regression branch. Distribution Focal Loss directly supervises the original logits R. Binary cross-entropy supervises the classification logits C. Use the repository criterion for training because a stock YOLO loss would skip γ when decoding the raw tensors.

## Target-Constrained Filter · Section 3.5

After inference and NMS, [TCF](../models/tcf.py) scores each constrained defect by its maximum IoU with any predicted host. An empty host set gives a score of zero. The default threshold retains scores ≥ 0.30. Hosts and unconstrained predictions pass through unchanged. For the six-class dataset, hosts are `insulator` and `hammer`, constrained defects are `broken`, `flashover` and `corrode`, and `nest` is unconstrained. TCF has no training parameters or loss term.

## Checkpoint compatibility

The S2D channel order, projected residual, head gate and placement of γ differ from the earlier public implementation. The head rejects legacy serialized modules and state dictionaries containing the old two-layer SE gate. To run earlier HSDNet weights, use the matching code revision. Train a new checkpoint to use the equations above. Even when individual tensor shapes agree, copying weights across these revisions can change predictions.
