"""Build class prototypes from the selected model's clean training features."""

import argparse

import torch

from advbp.config import DATASETS, add_experiment_args, centroid_path, split_path
from advbp.data import load_clouds, project_path
from advbp.models import load_model


@torch.no_grad()
def class_centroids(model, points, labels, batch_size, device):
    counts = torch.bincount(labels, minlength=model.num_classes)
    if len(counts) != model.num_classes or (counts == 0).any():
        raise ValueError(f"The training split must cover all {model.num_classes} classes")
    sums = torch.zeros(model.num_classes, model.feature_dim, dtype=torch.float64)
    for start in range(0, len(points), batch_size):
        batch = slice(start, start + batch_size)
        features = model.features(points[batch].to(device))
        sums.index_add_(0, labels[batch], features.cpu().double())
    return (sums / counts[:, None]).float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_experiment_args(parser)
    parser.add_argument("--train", help="Override the dataset training NPZ")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Try --device cpu.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    weights = project_path(args.weights or f"checkpoints/{args.dataset}")
    classes = DATASETS[args.dataset]
    model = load_model(args.model, weights, args.device, classes)
    train = project_path(args.train or split_path(args.dataset, "train"))
    points, labels = load_clouds(train, num_classes=classes)
    torch.manual_seed(args.seed)
    centroids = class_centroids(model, points, labels, args.batch_size, args.device)
    path = centroid_path(weights, args.model)
    torch.save(centroids, path)
    print(
        f"{args.dataset}/{args.model}: saved {classes} centroids from {len(points)} samples to {path.name}"
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
