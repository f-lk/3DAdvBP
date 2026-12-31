"""XYZ PointNet with input and feature transforms, compatible with IFDT weights."""

import torch
from torch import nn
from torch.nn import functional as F


class Transform(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.conv1 = nn.Conv1d(size, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, size * size)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        self.register_buffer("identity", torch.eye(size), persistent=False)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x))).max(dim=2).values
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        return self.fc3(x).reshape(-1, self.size, self.size) + self.identity


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stn = Transform(3)
        self.fstn = Transform(64)
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

    def forward(self, xyz):
        x = torch.bmm(xyz, self.stn(xyz.transpose(1, 2))).transpose(1, 2)
        x = F.relu(self.bn1(self.conv1(x)))
        x = torch.bmm(x.transpose(1, 2), self.fstn(x)).transpose(1, 2)
        x = F.relu(self.bn2(self.conv2(x)))
        return self.bn3(self.conv3(x)).max(dim=2).values


class PointNet(nn.Module):
    feature_dim = 256

    def __init__(self, num_classes=40):
        super().__init__()
        self.num_classes = num_classes
        self.feat = Encoder()
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.4)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)

    def features(self, xyz):
        """Map [batch, points, 3] to the penultimate 256-dimensional representation."""
        x = F.relu(self.bn1(self.fc1(self.feat(xyz))))
        return F.relu(self.bn2(self.dropout(self.fc2(x))))

    def forward(self, xyz):
        return self.fc3(self.features(xyz))
