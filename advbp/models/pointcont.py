"""PointConT classifier for XYZ point clouds.

The checkpoint uses a channel-wise softmax on q-k within each head. Its query
permutation and inverse cancel because this operation never mixes tokens.
"""

import torch
from torch import nn

from .pointnet2_utils import farthest_point_sample, index_points


def projection(cin, cout):
    return nn.Sequential(
        nn.Conv1d(cin, cout, 1, bias=False), nn.BatchNorm1d(cout), nn.LeakyReLU(0.2)
    )


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp1 = projection(width, width)
        self.mlp2 = nn.Sequential(nn.Conv1d(width, width, 1, bias=False), nn.BatchNorm1d(width))
        self.act = nn.LeakyReLU(0.2)

    def forward(self, features):
        return self.act(features + self.mlp2(self.mlp1(features)))


class Patches(nn.Module):
    def __init__(self, cin, width, count):
        super().__init__()
        self.count = count
        self.mlp_convs = nn.ModuleList(
            [nn.Conv2d(2 * cin, width, 1), nn.Conv2d(width, width, 1)]
        )
        self.mlp_bns = nn.ModuleList([nn.BatchNorm2d(width) for _ in range(2)])
        self.mlp_res = Residual(width)

    def forward(self, xyz, features):
        idx = farthest_point_sample(xyz, self.count, random_start=False)
        centers = index_points(xyz, idx)
        distances = (centers[:, :, None] - xyz[:, None]).square().sum(-1)
        neighbors = index_points(features, distances.argsort()[:, :, :16])
        anchors = index_points(features, idx).unsqueeze(2)
        patches = torch.cat(
            [anchors.expand_as(neighbors), neighbors - anchors], dim=-1
        ).permute(0, 3, 2, 1)
        for conv, bn in zip(self.mlp_convs, self.mlp_bns):
            patches = bn(conv(patches)).relu()
        return centers, self.mlp_res(patches.amax(2)), patches.mean(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, tokens):
        b, n, c = tokens.shape
        q, k, v = self.qkv(tokens).reshape(b, n, 3, 4, c // 4).unbind(2)
        gates = ((q - k) * (c // 4) ** -0.5).softmax(dim=-1)
        return tokens + self.proj((gates * v).reshape(b, n, c))


class PointConT(nn.Module):
    def __init__(self, num_classes=40):
        super().__init__()
        widths = [3, 64, 128, 256, 512, 1024]
        self.backbone = nn.Module()
        self.backbone.patch_abstraction = nn.ModuleList()
        self.backbone.patch_transformer = nn.ModuleList()
        self.backbone.patch_embedding = nn.ModuleList()
        for level, (cin, width) in enumerate(zip(widths, widths[1:])):
            self.backbone.patch_abstraction.append(Patches(cin, width, 512 >> level))
            self.backbone.patch_transformer.append(Attention(width))
            self.backbone.patch_embedding.append(
                nn.ModuleDict({"mlp": projection(2 * width, width)})
            )
        self.mlp1 = self.classifier_block(1024, 512)
        self.mlp2 = self.classifier_block(512, 256)
        self.output_layer = nn.Linear(256, num_classes)

    @staticmethod
    def classifier_block(cin, cout):
        return nn.ModuleDict(
            {
                "mlp": nn.Sequential(
                    nn.Linear(cin, cout, bias=False), nn.BatchNorm1d(cout), nn.LeakyReLU(0.2)
                )
            }
        )

    def features(self, xyz):
        features = xyz
        stages = self.backbone
        for patches, attention, embedding in zip(
            stages.patch_abstraction, stages.patch_transformer, stages.patch_embedding
        ):
            xyz, peak, avg = patches(xyz, features)
            merged = torch.cat([peak, attention(avg).transpose(1, 2)], dim=1)
            features = embedding["mlp"](merged).transpose(1, 2)
        pooled = features.amax(dim=1)
        return self.mlp2["mlp"](self.mlp1["mlp"](pooled))

    def forward(self, xyz):
        return self.output_layer(self.features(xyz))
