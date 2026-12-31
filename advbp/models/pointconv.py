"""
Classification Model
Author: Wenxuan Wu
Date: September 2019
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pointconv_utils import PointConvDensitySetAbstraction


@torch.no_grad()
def surface_normals(xyz):
    """Reproduce the 30-neighbor Open3D input used to train MN10 and SN16 PointConv."""
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError(
            "MN10 and SN16 PointConv need Open3D. Install requirements.txt."
        ) from exc
    search = o3d.geometry.KDTreeSearchParamKNN(knn=30)
    normals = []
    for cloud in xyz.detach().cpu().numpy():
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud))
        pcd.estimate_normals(search)
        normals.append(np.asarray(pcd.normals).copy())
    return torch.as_tensor(np.stack(normals), dtype=xyz.dtype, device=xyz.device)


class PointConvDensityClsSsg(nn.Module):
    def __init__(self, num_classes=40):
        super(PointConvDensityClsSsg, self).__init__()
        self.use_normals = num_classes in (10, 16)
        feature_dim = 6
        self.sa1 = PointConvDensitySetAbstraction(
            npoint=512,
            nsample=32,
            in_channel=feature_dim,
            mlp=[64, 64, 128],
            bandwidth=0.1,
            group_all=False,
        )
        self.sa2 = PointConvDensitySetAbstraction(
            npoint=128,
            nsample=64,
            in_channel=128 + 3,
            mlp=[128, 128, 256],
            bandwidth=0.2,
            group_all=False,
        )
        self.sa3 = PointConvDensitySetAbstraction(
            npoint=1,
            nsample=None,
            in_channel=256 + 3,
            mlp=[256, 512, 1024],
            bandwidth=0.4,
            group_all=True,
        )
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.7)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.7)
        self.fc3 = nn.Linear(256, num_classes)

    def features(self, xyz):
        # Keep XYZ differentiable. Normals are recomputed from each current cloud.
        features = surface_normals(xyz) if self.use_normals else xyz
        xyz = xyz.transpose(1, 2).contiguous()
        B, _, _ = xyz.shape
        l1_xyz, l1_points = self.sa1(xyz, features.transpose(1, 2).contiguous())
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        x = l3_points.view(B, 1024)
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        return x

    def forward(self, xyz):
        return self.fc3(self.features(xyz))
