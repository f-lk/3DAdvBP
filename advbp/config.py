"""Shared command-line choices and project-relative experiment paths."""

BASELINES = ("pointnet", "ssg", "dgcnn", "pct")

DATASETS = {"MN40": 40, "MN10": 10, "SN16": 16}
ATTACKS = (
    "Add",
    "Drop-200",
    "IFGM",
    "Perturb",
    "GeoA3",
    "KNN",
    "AdvPC",
    "L3A",
    "SIA",
    "P2F",
    "HiT",
    "SS-attack",
    "eidos",
)


def model_name(value):
    name = value.lower()
    return {
        "pointnet2": "ssg",
        "pointnet++": "ssg",
        "pointnet2_ssg": "ssg",
        "pointnet2_msg": "msg",
    }.get(name, name)


def dataset_name(value):
    name = value.upper()
    return {"MODELNET40": "MN40", "MODELNET10": "MN10", "SHAPENET16": "SN16"}.get(name, name)


def add_experiment_args(parser):
    parser.add_argument(
        "--model",
        type=model_name,
        choices=BASELINES,
        metavar="{pointnet,pointnet2,dgcnn,pct}",
        default="pointnet",
        help="PointNet, PointNet++ SSG, DGCNN or PCT",
    )
    parser.add_argument(
        "--dataset",
        type=dataset_name,
        choices=DATASETS,
        default="MN40",
        help="Dataset and class vocabulary",
    )
    parser.add_argument("--weights", help="Override checkpoints/<dataset>")
    parser.add_argument("--seed", type=int, default=4, help="Sampling seed")


def split_path(dataset, split):
    root = "data" if dataset == "MN40" else f"data/{dataset}"
    return f"{root}/{split}.npz"


def input_path(dataset, model, attack=None):
    if not attack:
        return split_path(dataset, "clean")
    if (dataset, model) == ("MN40", "pointnet"):
        return f"data/{attack}.npz"
    return f"data/{dataset}/{model}/{attack}.npz"


def centroid_path(weights, model):
    return weights / ("centroids.pt" if model == "pointnet" else f"centroids_{model}.pt")
