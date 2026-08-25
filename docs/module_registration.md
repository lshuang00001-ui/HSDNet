# Registering HSDNet Modules in Ultralytics YOLO11

The repository provides only HSDNet-specific modules, not a redistributed Ultralytics source tree. The custom modules must be visible to the Ultralytics model parser before `configs/hsdnet.yaml` can be loaded.

## Required classes

```text
SE_SPDConv       -> models/block.py
SplitOmniFusion  -> models/block.py
Detect_SEPS      -> models/head.py
```

TCF (`models/tcf.py`) is not part of the model parser because it is applied after inference/NMS.

## Recommended integration

Use a clean Ultralytics YOLO11 installation or source checkout compatible with your training environment.

1. Copy the definitions of `SEBlock`, `SE_SPDConv`, `OmniKernelLite`, and `SplitOmniFusion` into a custom module file visible from the Ultralytics package.
2. Copy `Detect_SEPS` and its helper classes into a custom head/module file.
3. Export/import these classes from the relevant Ultralytics `nn.modules` namespace.
4. In `ultralytics/nn/tasks.py`, import the three custom YAML-visible classes.
5. Extend `parse_model()` so channel arguments are constructed correctly.

A typical parser pattern is:

```python
# Conceptual snippet; adapt to the exact Ultralytics version.
if m is SE_SPDConv:
    c1 = ch[f]
    c2 = args[0]
    args = [c1, c2, *args[1:]]

elif m is SplitOmniFusion:
    c1 = ch[f]
    # YAML provides [alpha]; constructor expects (dim, alpha)
    args = [c1, *args]
    c2 = c1

elif m is Detect_SEPS:
    # YAML provides [nc, hidc]; append input channels from P3/P4/P5.
    args.append([ch[x] for x in f])
```

The exact location of these branches may differ between Ultralytics releases; preserve the surrounding parser logic of the installed version.

## YAML-visible names

The configuration intentionally uses:

```text
SE_SPDConv
SplitOmniFusion
Detect_SEPS
```

The manuscript name `SE-SPDConv` cannot be used as a Python identifier because of the hyphen.

## Quick parser check

After registration:

```python
from ultralytics import YOLO
model = YOLO("configs/hsdnet.yaml")
model.info()
```

The revised manuscript reports the final HSDNet summary as approximately:

```text
235 layers
2.80 M parameters
10.5 GFLOPs
```

Small differences can arise from Ultralytics-version changes in base modules or summary accounting. For manuscript replication, use the same framework revision used for the reported experiment.

## Common errors

`KeyError: 'SE_SPDConv'`, `KeyError: 'SplitOmniFusion'`, or `KeyError: 'Detect_SEPS'` means the parser cannot see the custom class.

Shape/channel errors usually indicate that the parser did not prepend the incoming channel count to `SE_SPDConv`/`SplitOmniFusion` or did not append the P3/P4/P5 channel list to `Detect_SEPS`.
