"""Sampling camera subsets and selecting their tracklets."""
from __future__ import annotations

import itertools
from math import comb

LEVELS = {"S01": (1, 2), "S04": (5, 10)}
N_SUBSETS, SEED = 5, 20261023


def draw_subsets(cameras, k, n, rng):
    """n distinct sorted k-camera drop sets (all of them when there are at most n)."""
    if comb(len(cameras), k) <= n:
        return [sorted(c) for c in itertools.combinations(cameras, k)]
    out = []
    while len(out) < n:
        c = sorted(rng.choice(cameras, k, replace=False).tolist())
        if c not in out:
            out.append(c)
    return out


def keep_nodes(nodes, dropped):
    """Node dict without the tracklets of dropped cameras (keys 'split/scene/camera|id')."""
    return {k: v for k, v in nodes.items() if k.split("|")[0].split("/")[-1] not in dropped}
