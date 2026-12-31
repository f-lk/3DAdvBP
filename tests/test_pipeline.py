"""Offline regression tests. No pretrained weights or benchmark data required."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from advbp.data import load_clouds, project_path
from advbp.defense import filter_cloud, guidance_loss, restore
from advbp.models import load_model
from advbp.models.detectors import majority_vote
from advbp.models.pointnet import PointNet
from build_centroids import class_centroids


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)

    def test_relative_paths(self):
        self.assertEqual(
            project_path("data/test.npz"), Path(__file__).resolve().parents[1] / "data/test.npz"
        )

    def test_npz_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.npz"
            data = np.zeros((3, 64, 6))
            labels = np.array([[1], [12], [38]])
            np.savez(path, adv_points=data, ori_labels=labels, target_label=labels + 1)
            xyz, y = load_clouds(path, limit=2)
            self.assertEqual(xyz.shape, (2, 64, 3))
            self.assertEqual(y.tolist(), [1, 12])
            for invalid in ([[1], [2]], [1, 1.5, 3], [0, 40, 5]):
                np.savez(path, data=data, label=invalid)
                with self.assertRaises(ValueError):
                    load_clouds(path)

    def test_vote_tie_and_majority(self):
        votes = torch.tensor([[9, 4, 4, 9], [7, 3, 3, 6], [3, 2, 1, 0]])
        self.assertEqual(majority_vote(votes).tolist(), [9, 3, 3])

    def test_filter_independent_cloud(self):
        xyz = torch.randn(64, 3)
        result, cutoff = filter_cloud(xyz, step=7, minimum=64)
        torch.testing.assert_close(result, xyz)
        self.assertEqual(cutoff, 64)
        result, cutoff = filter_cloud(xyz, step=7, minimum=20)
        self.assertEqual(result.shape, xyz.shape)
        self.assertTrue(result.isfinite().all())
        self.assertIn(cutoff, [64, 57, 50, 43, 36, 29, 22, 20])

    def test_centroids(self):
        model = PointNet().eval()
        xyz = torch.randn(80, 32, 3)
        y = torch.arange(40).repeat(2)
        with torch.no_grad():
            expected = model.features(xyz).reshape(2, 40, 256).mean(0)
        torch.testing.assert_close(class_centroids(model, xyz, y, 13, "cpu"), expected)
        with self.assertRaises(ValueError):
            class_centroids(model, xyz[:3], y[:3], 2, "cpu")

    def test_checkpoint_and_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.save(PointNet().state_dict(), Path(directory) / "pointnet.pt")
            model = load_model("pointnet", Path(directory), "cpu")
        xyz = torch.randn(2, 48, 3)
        guides = torch.tensor([0, 9])
        self.assertEqual(model(xyz).shape, (2, 40))
        centers = torch.randn(40, 256)
        centers[guides] = model.features(xyz)
        self.assertAlmostEqual(guidance_loss(model, xyz, guides, centers, 30.0).item(), 0.0)
        for objective in (None, centers):
            output = restore(model, xyz, guides, objective, iterations=2, radius=0.02)
            distance = (output - xyz).norm(dim=(1, 2))
            self.assertTrue((distance > 0).all())
            self.assertTrue((distance <= 0.02001).all())
            self.assertFalse(output.requires_grad)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
