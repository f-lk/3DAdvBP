"""Evaluate a point-cloud classifier, optionally applying 3DAdvBP."""

import argparse
import json
import math

import numpy as np
import torch

from advbp.config import (
    ATTACKS,
    DATASETS,
    add_experiment_args,
    centroid_path,
    input_path,
    model_name,
)
from advbp.data import load_clouds, project_path
from advbp.defense import filter_cloud, restore
from advbp.models import MODELS, load_model
from advbp.models.detectors import detector_names, detector_votes, majority_vote


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add_experiment_args(parser)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", help="Explicit NPZ path (overrides dataset defaults)")
    source.add_argument(
        "--attack", choices=ATTACKS, help="Select a precomputed adversarial split for the model"
    )
    parser.add_argument(
        "--output", help="Optional output NPZ including predictions and defended XYZ"
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device",
    )
    parser.add_argument("--limit", type=int, help="Evaluate the first N samples")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size")
    parser.add_argument(
        "--defend", action="store_true", help="Run filtering, voting and restoration"
    )
    parser.add_argument(
        "--detectors",
        type=model_name,
        choices=MODELS,
        nargs="+",
        help="Voting order (default: all other models)",
    )
    parser.add_argument(
        "--objective",
        choices=["centroid", "margin"],
        default="centroid",
        help="Restoration objective",
    )
    parser.add_argument(
        "--step", type=int, default=50, help="Decrease in the number of graph modes"
    )
    parser.add_argument(
        "--minimum", type=int, default=100, help="Smallest number of retained modes"
    )
    parser.add_argument("--iterations", type=int, default=50, help="Restoration steps")
    parser.add_argument("--budget", type=float, default=0.08, help="Step size factor")
    parser.add_argument("--radius", type=float, default=0.8, help="L2 projection radius")
    parser.add_argument(
        "--kappa", type=float, default=30.0, help="Margin for --objective margin"
    )
    args = parser.parse_args(argv)
    args.weights = args.weights or f"checkpoints/{args.dataset}"
    args.input = args.input or input_path(args.dataset, args.model, args.attack)
    if args.detectors is not None and not args.defend:
        parser.error("--detectors requires --defend")
    try:
        args.detectors = detector_names(args.model, args.detectors) if args.defend else ()
    except ValueError as exc:
        parser.error(str(exc))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Try --device cpu.")
    if min(args.batch_size, args.iterations, args.step, args.minimum) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("Batch size, iterations, step, minimum and limit must be positive")
    if not all(math.isfinite(x) and x >= 0 for x in (args.radius, args.budget, args.kappa)):
        parser.error("Radius, budget and kappa must be finite and nonnegative")
    if args.output:
        output = project_path(args.output)
        if output.suffix != ".npz" or output.resolve() == project_path(args.input).resolve():
            parser.error("Choose an output .npz distinct from the input")
    return args


def load_centroids(path, device, model):
    centers = torch.load(path, map_location=device, weights_only=True)
    if centers.shape != (model.num_classes, model.feature_dim) or not centers.isfinite().all():
        raise ValueError(f"Invalid {path.name}. Rebuild it with build_centroids.py")
    return centers


def evaluate(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = args.device
    weights = project_path(args.weights)
    classes = DATASETS[args.dataset]
    source = project_path(args.input)
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing input {args.input} for {args.dataset}/{args.model}. Supply a matching NPZ with --input or see README.md."
        )
    points, labels = load_clouds(source, args.limit, classes)
    model = load_model(args.model, weights, device, classes)
    if args.model not in ("pointnet", "dgcnn") and points.shape[1] < 512:
        raise ValueError(f"{args.model} requires at least 512 points per cloud")
    if args.model == "dgcnn" and points.shape[1] < 20:
        raise ValueError("DGCNN requires at least 20 points per cloud")
    centers = None
    if args.defend:
        if points.size(1) < max(512, args.minimum):
            raise ValueError(
                "Provide at least 512 points and set --minimum <= number of points"
            )
        if args.objective == "centroid":
            path = centroid_path(weights, args.model)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {path.name}. Run python build_centroids.py --dataset {args.dataset} --model {args.model} --weights {args.weights}"
                )
            centers = load_centroids(path, device, model)
        pool = {name: load_model(name, weights, device, classes) for name in args.detectors}
    print(
        f"{args.model} / {args.dataset} | {device} | {len(points)} samples | {points.size(1)} points",
        flush=True,
    )
    if args.defend:
        print(f"Detectors: {', '.join(args.detectors)} | objective: {args.objective}")
    # Keep the baseline sampling sequence independent of the detector pool and restoration.
    torch.manual_seed(args.seed)
    batches = points.split(args.batch_size)
    with torch.no_grad():
        arrays = {"baseline": torch.cat([model(b.to(device)).argmax(1).cpu() for b in batches])}
    if args.defend:
        results = {}
        for index, batch in enumerate(batches):
            record = {}
            clouds, cutoffs = zip(*(filter_cloud(p, args.step, args.minimum) for p in batch))
            filtered = torch.stack(clouds).to(device)
            votes = detector_votes(pool, filtered)
            guides = majority_vote(votes)
            defended = restore(
                model,
                filtered,
                guides,
                centers,
                iterations=args.iterations,
                budget=args.budget,
                radius=args.radius,
                kappa=args.kappa,
            )
            with torch.no_grad():
                record.update(
                    filtered=model(filtered).argmax(1),
                    guide=guides,
                    defended=model(defended).argmax(1),
                )
            if args.output:
                record.update(data=defended, votes=votes, cutoff=torch.tensor(cutoffs))
            print(f"Defended {index * args.batch_size + len(batch)}/{len(points)}", flush=True)
            for key, tensor in record.items():
                results.setdefault(key, []).append(tensor.cpu())
        arrays.update({key: torch.cat(parts) for key, parts in results.items()})
    for key in ("baseline", "filtered", "guide", "defended"):
        if key in arrays:
            correct = (arrays[key] == labels).sum().item()
            print(f"{key:>9}  {correct}/{len(labels)}  {100*correct/len(labels):.2f}%")
    if args.output:
        path = project_path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, label=labels, settings=json.dumps(vars(args)), **arrays)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    try:
        evaluate(parse_args())
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
