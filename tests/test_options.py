"""Check model switches and data isolation without downloading assets."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from advbp.config import BASELINES, DATASETS, centroid_path, input_path, split_path
from advbp.data import load_clouds
from advbp.models import MODELS, build_model
from advbp.models.detectors import detector_names
from evaluate import load_centroids, parse_args


class OptionsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(4)

    def test_default_and_aliases(self):
        args = parse_args([])
        self.assertEqual(
            (args.dataset, args.model, args.input, args.weights),
            ("MN40", "pointnet", "data/clean.npz", "checkpoints/MN40"),
        )
        self.assertEqual(input_path("MN40", "pointnet", "IFGM"), "data/IFGM.npz")
        args = parse_args(["--dataset", "modelnet10", "--model", "PointNet2", "--defend"])
        self.assertEqual(args.input, "data/MN10/clean.npz")
        self.assertEqual(args.weights, "checkpoints/MN10")
        self.assertEqual(args.model, "ssg")
        self.assertNotIn("ssg", args.detectors)
        self.assertIn("pointnet", args.detectors)
        args = parse_args(["--dataset", "ShapeNet16", "--model", "DGCNN", "--attack", "IFGM"])
        self.assertEqual(args.input, "data/SN16/dgcnn/IFGM.npz")
        args = parse_args(
            [
                "--dataset",
                "mn10",
                "--model",
                "pct",
                "--input",
                "custom.npz",
                "--weights",
                "other",
            ]
        )
        self.assertEqual((args.input, args.weights), ("custom.npz", "other"))

    def test_only_four_baselines(self):
        for ds in DATASETS:
            for name in ("pointnet", "pointnet2", "dgcnn", "pct"):
                args = parse_args(["--model", name, "--dataset", ds, "--defend"])
                self.assertEqual(len(args.detectors), 7)
                self.assertNotIn(args.model, args.detectors)
        for detector in set(MODELS) - set(BASELINES):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["--model", detector])

    def test_held_out_classifier(self):
        for name in BASELINES:
            self.assertEqual(set(detector_names(name)), set(MODELS) - {name})
        with self.assertRaises(ValueError):
            detector_names("pointnet", ["pointnet", "dgcnn"])
        with self.assertRaises(ValueError):
            detector_names("ssg", ["pointnet", "pointnet"])

    def test_separate_resources(self):
        paths = {centroid_path(Path("checkpoints", d), m) for d in DATASETS for m in BASELINES}
        self.assertEqual(len(paths), len(BASELINES) * len(DATASETS))
        self.assertEqual(len({split_path(d, "train") for d in DATASETS}), 3)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "test.npz"
            np.savez(file, data=np.zeros((1, 32, 3)), label=[12])
            load_clouds(file, num_classes=16)
            with self.assertRaises(ValueError):
                load_clouds(file, num_classes=10)
            path = Path(tmp) / "centroids.pt"
            torch.save(torch.zeros(16, 256), path)
            with self.assertRaises(ValueError):
                load_centroids(path, "cpu", build_model("pointnet", 10))
            with self.assertRaises(ValueError):
                load_centroids(path, "cpu", build_model("curvenet", 16))

    def test_all_classifiers_and_gradients(self):
        for name in BASELINES:
            with self.subTest(name=name):
                model = build_model(name, 10).eval().requires_grad_(False)
                xyz = torch.randn(1, 512, 3, requires_grad=True)
                with torch.no_grad():
                    self.assertEqual(model(xyz).shape, (1, 10))
                features = model.features(xyz)
                self.assertEqual(features.shape, (1, model.feature_dim))
                (grad,) = torch.autograd.grad(features.square().sum(), xyz)
                self.assertTrue(grad.isfinite().all())
                self.assertGreater(grad.norm().item(), 0)
