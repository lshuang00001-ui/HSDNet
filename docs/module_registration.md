# Constructing HSDNet

The repository builds the graph locally with Ultralytics 8.3.40. No edits to site-packages are required. The stock Ultralytics YAML loader does not recognize the custom layers. Use the repository scripts or the constructor below from the repository root.

```python
import torch
from models.hsdnet import HSDNet

model = HSDNet("configs/hsdnet.yaml", verbose=True).eval()
with torch.inference_mode():
    predictions, levels = model(torch.zeros(1, 3, 640, 640))
print(model.stride.tolist())       # [8, 16, 32]
print(predictions.shape)           # [1, 10, 8400]
```

The example initializes random weights. Predictions contain four decoded box coordinates and six class probabilities per location. NMS and TCF run outside the network.

## Graph choices and limits

- The graph uses the 512-channel P3/8 convolution label from Fig. 2 before width scaling. The configuration keeps the existing three-scale YOLO11 path to the head.
- The default scale is n. A width factor of 0.25 applies to the nominal 256-channel SE-SPDConv output and detection-head hidden width, giving 64 channels each. The paper does not uniquely specify the resolved graph or the exact implementation of width scaling.
- The equations in Sections 3.1–3.4 determine the feature order, residual, SE gate, scale placement and loss reductions. See [model structure](model_structure.md). The 7×1 convolution uses padding (3, 0) to preserve the branch height and width.
- Training uses the local HSDNetLoss with Ultralytics task-aligned assignment and its class targets. Classification sums over classes and averages over prediction sites. CIoU and the four-side DFL are averaged over positive sites. The final trainer-facing scalar follows the Ultralytics batch-size convention.
- The three detection levels use the raw order regression then classification. A trained checkpoint from this implementation can be opened with Ultralytics YOLO when this repository is on the Python import path.

## Profiling

### Original experimental model

[Table 4](../results/main_results.md) is the reference for HSDNet at 640 × 640. The authors measured **235 layers, 2.80 M parameters and 10.5 GFLOPs**.

### Implementation check for this revision

The local check used the graph constructed from `configs/hsdnet.yaml` with Ultralytics 8.3.40 and PyTorch 2.5.1 at 640 × 640. The profiler counted 313 layers, 2,782,077 parameters and 13.1 GFLOPs before fusion. After fusion it counted 250 layers, 2,775,733 parameters and 13.0 GFLOPs.

This reconstruction differs from the original experimental model in its complexity measurements. Identifying the cause requires the original resolved graph, channel widths and profiling procedure. The implementation check did not evaluate detection accuracy on the private dataset.
