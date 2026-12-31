"""All classifiers take [batch, points, 3] and expose their penultimate features."""

from types import SimpleNamespace

import torch

from .curvenet import CurveNet
from .dgcnn import DGCNN
from .pct import Pct
from .pointcont import PointConT
from .pointconv import PointConvDensityClsSsg
from .pointnet import PointNet
from .pointnet2_msg import PointNet2MSG
from .pointnet2_ssg import PointNet2SSG

MODELS = ("pointnet", "msg", "ssg", "dgcnn", "pointcont", "pointconv", "pct", "curvenet")


def build_model(name, num_classes=40):
    cfg = SimpleNamespace(num_class=num_classes, k=20, emb_dims=1024, dropout=0.5)
    factories = {
        "pointnet": lambda: PointNet(num_classes),
        "msg": lambda: PointNet2MSG(num_classes, normal_channel=False),
        "ssg": lambda: PointNet2SSG(num_classes, normal_channel=False),
        "dgcnn": lambda: DGCNN(cfg),
        "pointcont": lambda: PointConT(num_classes),
        "pointconv": lambda: PointConvDensityClsSsg(num_classes),
        "pct": lambda: Pct(cfg, output_channels=num_classes),
        "curvenet": lambda: CurveNet(num_classes),
    }
    model = factories[name]()
    model.num_classes = num_classes
    model.feature_dim = 512 if name == "curvenet" else 256
    return model


def load_model(name, directory, device, num_classes=40):
    path = directory / f"{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}.pt in {directory}. See README.md for setup.")
    model = build_model(name, num_classes)
    state = torch.load(path, map_location="cpu", weights_only=True)
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise ValueError(
            f"{path} is incompatible with {name} for {num_classes} classes. Check --dataset and --weights."
        ) from exc
    return model.to(device).eval().requires_grad_(False)
