"""Geometric must-links and average-linkage merging with camera constraints."""
from __future__ import annotations

from collections import defaultdict
import numpy as np
from . import association_variants as av

am = av.am
SPLITS = {}                     # per-scene split override (e.g. {"S06": "test"}); default train/validation
MUST = (None, 2.0, 4.0, 6.0, 8.0)
GATES = (None, 0.2)
CANNOT = (None, 25.0, 50.0)
CONFIGS = [(d, g, D) for d in MUST for g in (GATES if d is not None else (None,)) for D in CANNOT]
BASELINE = (None, None, None)
SCENES = {}


def apply_must_links(uf, cam_bits, ordered_pairs, neg, gate, s):
    """Union must-link index pairs in order unless the clusters share a camera, are cannot-linked or fail the gate."""
    masks = av.camera_masks(uf, cam_bits)
    members = defaultdict(set)
    for x in range(len(cam_bits)):
        members[uf.find(x)].add(x)
    applied = 0
    for i, j in ordered_pairs:
        if gate is not None and s[i, j] < gate:
            continue
        ri, rj = uf.find(i), uf.find(j)
        if ri == rj or masks[ri] & masks[rj]:
            continue
        if neg and any(neg.get(a, set()) & members[rj] for a in members[ri]):
            continue
        uf.union(i, j)
        root = uf.find(i)
        other = rj if root == ri else ri
        masks[root] = masks[ri] | masks[rj]
        masks.pop(other)
        members[root] = members.pop(ri) | members.pop(rj)
        applied += 1
    return applied


def merge_sequence_cl(uf, cam_bits, s, t_min, neg):
    """Average linkage with a cluster-level cannot-link veto inherited through merges."""
    masks = av.camera_masks(uf, cam_bits)
    merges = []
    n = len(cam_bits)
    roots = sorted({uf.find(x) for x in range(n)})
    index = {r: k for k, r in enumerate(roots)}
    member = np.zeros((len(roots), n))
    for x in range(n):
        member[index[uf.find(x)], x] = 1.0
    sizes = member.sum(1)
    sim = member @ s @ member.T / np.outer(sizes, sizes)
    cmask = np.array([masks[r] for r in roots], dtype=np.uint64)
    blocked = np.zeros((len(roots), len(roots)), dtype=bool)
    if neg:
        adjacency = np.zeros((n, n))
        for a, others in neg.items():
            adjacency[a, list(others)] = 1.0
        blocked = (member @ adjacency @ member.T) > 0
    active = np.ones(len(roots), dtype=bool)
    rep = list(roots)
    while True:
        valid = (cmask[:, None] & cmask[None, :]) == 0
        valid &= active[:, None] & active[None, :]
        valid &= ~blocked
        np.fill_diagonal(valid, False)
        scores = np.where(valid, sim, -np.inf)
        flat = int(np.argmax(scores))
        a, b = divmod(flat, len(roots))
        best = scores[a, b]
        if not np.isfinite(best) or best < t_min:
            return merges
        merges.append((float(best), rep[a], rep[b]))
        sim[a] = sim[:, a] = (sizes[a] * sim[a] + sizes[b] * sim[b]) / (sizes[a] + sizes[b])
        sizes[a] += sizes[b]
        cmask[a] |= cmask[b]
        blocked[a] |= blocked[b]
        blocked[:, a] |= blocked[:, b]
        active[b] = False


def constrained_mappings(scene, config, thresholds):
    """{threshold: payload-style mapping} for one scene and constraint config (both off == V4)."""
    sc = SCENES[scene]
    tracklets, kwargs, e, s, cam_bits = sc["tracklets"], sc["kwargs"], sc["e"], sc["s"], sc["cam_bits"]
    d, g, D = config
    must = sc["must"][d] if d is not None else []
    neg = sc["neg"][D] if D is not None else {}
    linker_embeddings = list(e)
    out = {}

    def base_for(t):
        uf = av.repaired(tracklets, linker_embeddings, kwargs, t)
        apply_must_links(uf, cam_bits, must, neg, g, s)
        return uf

    low = [t for t in thresholds if t <= av.REPAIR_FLOOR]
    if low:
        base = base_for(av.REPAIR_FLOOR)
        merges = merge_sequence_cl(av.replay(base, [], 0), cam_bits, s, min(low), neg)
        for t in low:
            out[t] = am._mapping_from_components(tracklets, av.replay(base, merges, t))
    for t in (t for t in thresholds if t > av.REPAIR_FLOOR):
        base = base_for(t)
        merges = merge_sequence_cl(av.replay(base, [], 0), cam_bits, s, t, neg)
        out[t] = am._mapping_from_components(tracklets, av.replay(base, merges, t))
    return {t: {f"{c}|{i}": gid for (c, i), gid in m.items()} for t, m in out.items()}
