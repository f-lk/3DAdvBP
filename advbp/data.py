"""Project-relative resources and labeled point clouds."""

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    return ROOT / value


def load_clouds(path, limit=None, num_classes=40):
    with np.load(path, allow_pickle=False) as archive:
        for x, y in (
            ("adv_points", "ori_labels"),
            ("data", "label"),
            ("test_pc", "test_label"),
        ):
            if x in archive and y in archive:
                points, labels = archive[x], archive[y]
                break
        else:
            raise ValueError(
                f"{path.name}: expected adv_points/ori_labels, data/label or test_pc/test_label"
            )
    if points.ndim != 3 or min(points.shape[:2]) < 1 or points.shape[2] < 3:
        raise ValueError("Expected point clouds of shape [samples, points, channels >= 3]")
    if labels.shape not in ((len(points),), (len(points), 1)):
        raise ValueError("Expected exactly one class label per sample")
    xyz = np.ascontiguousarray(points[:limit, :, :3], dtype=np.float32)
    labels = labels[:limit].reshape(-1)
    if not np.isfinite(xyz).all() or not np.isin(labels, np.arange(num_classes)).all():
        raise ValueError(
            f"Expected finite XYZ values and integer class IDs from 0 through {num_classes-1}"
        )
    return torch.from_numpy(xyz), torch.from_numpy(labels.astype(np.int64))
