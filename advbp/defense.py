"""Dynamic graph filtering and geometry-constrained point-cloud restoration."""

import math

import torch
from torch.nn import functional as F


def neighbors(xyz, k):
    """Find the k nearest other points, explicitly excluding the diagonal."""
    d = torch.cdist(xyz, xyz, compute_mode="donot_use_mm_for_euclid_dist")
    d.diagonal(dim1=-2, dim2=-1).fill_(torch.inf)
    return d.topk(k, largest=False)


def outlier_count(xyz):
    scores = neighbors(xyz, 4).values.square().mean(-1)
    return (scores > scores.mean() + 3 * scores.std()).sum().item()


@torch.no_grad()
def filter_cloud(xyz, step=50, minimum=100):
    """Eq. 3. Use one eigendecomposition per sample and prefer larger cutoffs on ties."""
    n = len(xyz)
    if not 1 <= minimum <= n or step < 1 or n < 10:
        raise ValueError("Invalid spectral cutoff, step or point count")
    # IFDT uses a 10-neighbor graph including the query point itself.
    xyz = xyz.double()
    best, cutoff, fewest = xyz, n, outlier_count(xyz)
    if fewest == 0 or minimum == n:
        return best.float(), cutoff
    graph = xyz.new_zeros(n, n).scatter_(1, neighbors(xyz, 9).indices, 1)
    graph = torch.maximum(graph, graph.T)
    laplacian = torch.diag(graph.sum(1)) - graph
    # A real symmetric Laplacian gives orthonormal modes in ascending frequency.
    _, basis = torch.linalg.eigh(laplacian)
    signal = basis.T @ xyz
    for keep in [*range(n - step, minimum, -step), minimum]:
        if fewest == 0:
            break
        candidate = basis[:, :keep] @ signal[:keep]
        count = outlier_count(candidate)
        if count < fewest:
            best, cutoff, fewest = candidate, keep, count
    return best.float(), cutoff


def gather_neighbors(xyz, indices):
    batch = torch.arange(len(xyz), device=xyz.device)[:, None, None]
    return xyz[batch, indices]


def estimate_normals(xyz):
    """Local PCA using 30 points including the query, as in IFDT's Open3D step."""
    indices = neighbors(xyz, 29).indices
    patch = torch.cat((xyz.unsqueeze(2), gather_neighbors(xyz, indices)), dim=2)
    centered = patch - patch.mean(2, keepdim=True)
    covariance = centered.transpose(-1, -2) @ centered
    return torch.linalg.eigh(covariance).eigenvectors[..., 0]


def curvature(xyz, normals, k):
    indices = neighbors(xyz.detach(), k).indices
    offsets = gather_neighbors(xyz, indices) - xyz.unsqueeze(2)
    directions = F.normalize(offsets, dim=-1)
    return (directions * normals.unsqueeze(2)).sum(-1).abs().mean(-1)


def geometry_loss(xyz, reference, normals, original_curvature):
    # Match each moving point to its nearest reference point before comparing curvature.
    with torch.no_grad():
        match = torch.cdist(xyz, reference, compute_mode="donot_use_mm_for_euclid_dist").argmin(
            -1
        )
        aligned = normals.gather(1, match.unsqueeze(-1).expand(-1, -1, 3))
    current = curvature(xyz, aligned, 8)
    return F.mse_loss(current, original_curvature.gather(1, match))


def guidance_loss(model, xyz, guides, centroids, kappa):
    if centroids is not None:
        delta = model.features(xyz) - centroids[guides]
        return delta.norm(dim=1).mean()
    # Alternative objective used by the IFDT experiment scripts.
    scores = model(xyz)
    selected = scores.gather(1, guides[:, None]).squeeze(1)
    other = scores.scatter(1, guides[:, None], -torch.inf).amax(1)
    return (other - selected + kappa).relu().mean()


def restore(
    model, filtered, guides, centroids, *, iterations=50, budget=0.08, radius=0.8, kappa=30.0
):
    """Minimize feature distance (Eqs. 5–6) or IFDT margin under a per-cloud L2 bound."""
    if iterations < 1 or min(radius, budget) < 0:
        raise ValueError("Invalid optimization settings")
    reference = filtered.detach()
    normals = estimate_normals(reference)
    original_curvature = curvature(reference, normals, 2)
    step = budget * math.sqrt(reference[0].numel()) / iterations
    xyz = reference + torch.randn_like(reference) * 1e-7
    for i in range(iterations):
        xyz.requires_grad_(True)
        loss = guidance_loss(model, xyz, guides, centroids, kappa)
        weight = max(1.0, 100.0 * (1 - i / iterations))
        loss = loss + weight * geometry_loss(xyz, reference, normals, original_curvature)
        (grad,) = torch.autograd.grad(loss, xyz)
        with torch.no_grad():
            direction = grad / (grad.norm(dim=(1, 2), keepdim=True) + 1e-9)
            change = xyz - step * direction - reference
            scale = radius / (change.norm(dim=(1, 2), keepdim=True) + 1e-9)
            xyz = reference + change * scale.clamp(max=1)
    return xyz
