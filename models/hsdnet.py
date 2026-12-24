"""Build the paper's YOLO11n graph without editing the installed framework."""

from copy import deepcopy
from pathlib import Path

import torch
import yaml
from torch import nn
from ultralytics.nn.modules import C2PSA, C3k2, SPPF, Concat, Conv
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.ops import make_divisible
from ultralytics.utils.torch_utils import initialize_weights

from .block import SE_SPDConv, SplitOmniFusion
from .head import Detect_SEPS
from .loss import HSDNetLoss

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "hsdnet.yaml"


def _build_graph(config):
    """Resolve only the operations in configs/hsdnet.yaml, using YOLO11 width/depth scaling."""
    scale = config.get("scale", "n")
    depth, width, cap = config["scales"][scale]

    def channels(n):
        return make_divisible(min(n, cap) * width, 8)

    blocks = {"Conv": Conv, "C3k2": C3k2, "SPPF": SPPF, "C2PSA": C2PSA, "SE_SPDConv": SE_SPDConv}
    layers, outputs, save = [], [], set()
    for i, (source, repeats, name, args) in enumerate(config["backbone"] + config["head"]):
        sources = source if isinstance(source, list) else [source]
        inputs = [outputs[j] if i else config.get("ch", 3) for j in sources]
        save.update(j % i for j in sources if j != -1)
        c1 = inputs[0]
        if name in blocks:
            c2 = channels(args[0])
            params = list(args[1:])
            if name in ("C3k2", "C2PSA"):
                if name == "C3k2" and scale in ("m", "l", "x"):
                    params[0] = True
                params.insert(0, max(round(repeats * depth), 1))
            layer = blocks[name](c1, c2, *params)
        elif name == "nn.Upsample":
            c2, layer = c1, nn.Upsample(*args)
        elif name == "Concat":
            c2, layer = sum(inputs), Concat(*args)
        elif name == "SplitOmniFusion":
            c2, layer = c1, SplitOmniFusion(c1, *args)
        elif name == "Detect_SEPS":
            c2 = config["nc"]
            layer = Detect_SEPS(nc=c2, hidc=channels(args[1]), ch=inputs)
        else:
            raise ValueError(f"Unsupported HSDNet layer {i}: {name}")
        layer.i, layer.f, layer.type = i, source, name
        layer.np = sum(p.numel() for p in layer.parameters())
        layers.append(layer)
        outputs.append(c2)
    if not isinstance(layers[-1], Detect_SEPS):
        raise ValueError("HSDNet requires a final Detect_SEPS layer")
    return nn.Sequential(*layers), sorted(save)


class HSDNet(DetectionModel):
    """Use the Ultralytics detector lifecycle with a local graph and criterion."""

    def __init__(self, cfg=CONFIG, nc=None, verbose=False):
        # DetectionModel.__init__ would invoke the stock parser, which has no HSDNet blocks.
        nn.Module.__init__(self)
        self.yaml = deepcopy(cfg) if isinstance(cfg, dict) else yaml.safe_load(Path(cfg).read_text())
        if nc is not None:
            self.yaml["nc"] = nc
        self.model, self.save = _build_graph(self.yaml)
        self.nc = self.yaml["nc"]
        self.names = dict(enumerate(map(str, range(self.nc))))
        self.inplace = True
        self.end2end = False
        head = self.model[-1]
        with torch.no_grad():
            levels = self.forward(torch.zeros(1, self.yaml.get("ch", 3), 256, 256))
        head.stride = self.stride = torch.tensor([256 / x.shape[-2] for x in levels])
        head.bias_init()
        initialize_weights(self)
        if verbose:
            self.info()

    def init_criterion(self):
        return HSDNetLoss(self)
