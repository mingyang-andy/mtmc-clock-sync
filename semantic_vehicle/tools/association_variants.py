"""Descriptor normalization and same-camera repair. The paper uses V4."""
from __future__ import annotations

import numpy as np
from . import association_module as am

GRID = sorted({round(float(t), 2) for t in np.r_[np.arange(0.20, 0.885, 0.02), np.arange(0.90, 0.995, 0.01)]})
REPAIR_FLOOR = 0.90
KNN, KNN_LAMBDA = 20, 0.3


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def embeddings_for(variant, embeddings, cams):
    e = unit(np.stack([am._feature_mean(v) for v in embeddings]).astype(np.float64))
    if variant in ("V1a", "V4"):
        e = unit(e - e.mean(0, keepdims=True))
    elif variant == "V1b":
        out = e.copy()
        for c in np.unique(cams):
            out[cams == c] -= e[cams == c].mean(0, keepdims=True)
        e = unit(out)
    return e.astype(np.float32)


def similarity(variant, e, cams):
    s = (e @ e.T).astype(np.float64)
    if variant == "V3":
        cross = cams[:, None] != cams[None, :]
        masked = np.where(cross, s, -np.inf)
        k = min(KNN, max(1, cross.sum(1).min()))
        nn = np.argsort(-masked, axis=1)[:, :k]
        member = np.zeros_like(s, dtype=np.float32)
        np.put_along_axis(member, nn, 1.0, axis=1)
        member *= cross
        inter = member @ member.T
        sizes = member.sum(1)
        jaccard = inter / np.maximum(sizes[:, None] + sizes[None, :] - inter, 1)
        s = (1 - KNN_LAMBDA) * s + KNN_LAMBDA * jaccard
    return s


def repaired(tracklets, embeddings, kwargs, threshold):
    uf, stats = am.UnionFind(len(tracklets)), am.JointMatchingStats()
    same_min = kwargs.get("same_camera_min_sim")
    am._repair_same_camera_fragments(
        tracklets, embeddings, uf, stats, kwargs.get("same_camera_policy", "non_overlap_high_sim"),
        max(threshold, REPAIR_FLOOR) if same_min is None else same_min, kwargs.get("same_camera_max_gap", 300),
        kwargs.get("same_camera_min_motion_score", 0.0), kwargs.get("same_camera_max_center_speed", 0.0),
        kwargs.get("same_camera_max_size_ratio", 0.0), kwargs.get("tracklet_similarity_mode", "mean"),
        kwargs.get("tracklet_similarity_topk", 8), motion_predict=kwargs.get("same_camera_motion_predict", False),
        appearance_continuity=kwargs.get("same_camera_appearance_continuity", False),
        continuity_min_sim=kwargs.get("same_camera_continuity_min_sim", 0.0),
        max_predict_error_ratio=kwargs.get("same_camera_max_predict_error_ratio", 0.0))
    return uf


def camera_masks(uf, cam_bits):
    masks = {}
    for i, bit in enumerate(cam_bits):
        r = uf.find(i)
        masks[r] = masks.get(r, 0) | bit
    return masks


def replay(base_uf, merges, t):
    uf = am.UnionFind(len(base_uf.parent))
    uf.parent = list(base_uf.parent)
    for value, a, b in merges:
        if value >= t:
            uf.union(a, b)
    return uf
