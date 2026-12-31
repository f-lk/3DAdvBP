"""One vote per non-victim classifier, in the order used to break ties."""

import torch

from . import MODELS


def detector_names(victim, requested=None):
    names = (
        tuple(requested) if requested is not None else tuple(m for m in MODELS if m != victim)
    )
    if victim in names:
        raise ValueError("The evaluated model cannot vote in its own detector pool")
    if not names or len(names) != len(set(names)):
        raise ValueError("Choose one or more distinct detectors")
    return names


def majority_vote(votes):
    """Return the first most frequent class in each row of [B, detectors]."""
    counts = (votes[:, :, None] == votes[:, None, :]).sum(dim=2)
    return votes.gather(1, counts.argmax(dim=1, keepdim=True)).squeeze(1)


@torch.no_grad()
def detector_votes(pool, xyz):
    return torch.stack([model(xyz).argmax(1) for model in pool.values()], dim=1)
