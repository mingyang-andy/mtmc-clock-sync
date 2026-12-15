"""Co-location search and graph-based relative offset estimation."""
from __future__ import annotations

from collections import defaultdict
import itertools
import numpy as np

SPEED_WINDOW, MIN_SPEED = 1.0, 2.0
OVERLAP_RADIUS, MIN_OVERLAP_POINTS = 5.0, 200
CO_DIST, MIN_COMMON = 4.0, 10
COARSE = np.round(np.arange(-20.0, 20.0001, 0.5), 1)
FINE_SPAN, FINE_STEP = 1.0, 0.1
MIN_PEAK, PEAK_RATIO = 5, 2.0


def point_speeds(t, xy):
    """Speed (m/s) at every point from the displacement over +-SPEED_WINDOW seconds."""
    lo = np.searchsorted(t, t - SPEED_WINDOW)
    hi = np.searchsorted(t, t + SPEED_WINDOW, side="right") - 1
    dt = t[hi] - t[lo]
    dist = np.linalg.norm(xy[hi] - xy[lo], axis=1)
    return np.where(dt > 0, dist / np.maximum(dt, 1e-9), 0.0)


def camera_points(tracks, keys, cams):
    """{camera: dict of arrays step, track, x, y, speed} over all points of the camera's tracklets."""
    out = defaultdict(lambda: defaultdict(list))
    for i, key in enumerate(keys):
        t, xy = tracks[key]
        if len(t) < 2:
            continue
        rows = out[cams[i]]
        rows["step"].append(np.rint(t * 10).astype(np.int64))
        rows["track"].append(np.full(len(t), i))
        rows["x"].append(xy[:, 0])
        rows["y"].append(xy[:, 1])
        rows["speed"].append(point_speeds(t, xy))
    return {c: {k: np.concatenate(v) for k, v in rows.items()} for c, rows in out.items()}


def overlap_points(pa, pb):
    """Moving point pairs within OVERLAP_RADIUS, ignoring time."""
    from scipy.spatial import cKDTree
    ma, mb = pa["speed"] >= MIN_SPEED, pb["speed"] >= MIN_SPEED
    if not ma.any() or not mb.any():
        return 0
    return int(cKDTree(np.c_[pb["x"][mb], pb["y"][mb]]).count_neighbors(cKDTree(np.c_[pa["x"][ma], pa["y"][ma]]), OVERLAP_RADIUS))


def colocated_count(pa, pb, shift_steps, time_mask=None):
    """A tracklets with a B partner (B clock + shift) sharing >= MIN_COMMON steps, median distance <= CO_DIST and
    both median speeds >= MIN_SPEED."""
    import pandas as pd
    sel = np.ones(len(pa["step"]), dtype=bool) if time_mask is None else time_mask
    a = pd.DataFrame({"step": pa["step"][sel], "a": pa["track"][sel], "xa": pa["x"][sel], "ya": pa["y"][sel],
                      "sa": pa["speed"][sel]})
    b = pd.DataFrame({"step": pb["step"] + shift_steps, "b": pb["track"], "xb": pb["x"], "yb": pb["y"], "sb": pb["speed"]})
    m = a.merge(b, on="step")
    if m.empty:
        return 0
    m["d"] = np.hypot(m["xa"] - m["xb"], m["ya"] - m["yb"])
    g = m.groupby(["a", "b"]).agg(n=("d", "size"), med=("d", "median"), sa=("sa", "median"), sb=("sb", "median"))
    ok = g[(g["n"] >= MIN_COMMON) & (g["med"] <= CO_DIST) & (g["sa"] >= MIN_SPEED) & (g["sb"] >= MIN_SPEED)]
    return int(ok.index.get_level_values("a").nunique())


def plateau_centre(grid, tied):
    """Centre of the longest contiguous run of tied maxima (the count is flat within the co-location tolerance)."""
    best, start = (0, 0), None
    for k, flag in enumerate(list(tied) + [False]):
        if flag and start is None:
            start = k
        if not flag and start is not None:
            if k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    lo, hi = best
    return float(np.round(0.5 * (grid[lo] + grid[hi - 1]), 1))


def scan(pa, pb, time_mask=None):
    """(delta seconds or None, peak count, coarse curve) for B relative to A."""
    coarse = np.array([colocated_count(pa, pb, int(round(d * 10)), time_mask) for d in COARSE])
    best = float(COARSE[int(np.argmax(coarse))])
    fine_grid = np.round(np.arange(best - FINE_SPAN, best + FINE_SPAN + 1e-9, FINE_STEP), 1)
    fine = np.array([colocated_count(pa, pb, int(round(d * 10)), time_mask) for d in fine_grid])
    top = fine.max()
    delta = plateau_centre(fine_grid, fine == top)
    reliable = top >= MIN_PEAK and top >= PEAK_RATIO * max(np.median(coarse), 1e-9)
    return (delta if reliable else None), int(top), coarse.tolist()


def solve_offsets(cameras, estimates):
    """Corrections c per camera from {(A, B): (delta_AB, weight)} with c_B - c_A = delta_AB; weighted mean 0 per
    connected component; cameras without estimates get 0."""
    parent = {c: c for c in cameras}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c
    for a, b in estimates:
        parent[find(a)] = find(b)
    out = {c: 0.0 for c in cameras}
    groups = defaultdict(list)
    for c in cameras:
        groups[find(c)].append(c)
    for members in groups.values():
        edges = [(a, b, d, w) for (a, b), (d, w) in estimates.items() if a in members]
        if not edges:
            continue
        index = {c: k for k, c in enumerate(members)}
        weight = defaultdict(float)
        rows, rhs = [], []
        for a, b, d, w in edges:
            row = np.zeros(len(members))
            row[index[b]], row[index[a]] = np.sqrt(w), -np.sqrt(w)
            rows.append(row)
            rhs.append(np.sqrt(w) * d)
            weight[a] += w
            weight[b] += w
        constraint = np.array([weight[c] for c in members])          # gauge: weighted mean correction = 0
        rows.append(constraint / max(constraint.sum(), 1e-9))
        rhs.append(0.0)
        solution = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
        for c, value in zip(members, solution):
            out[c] = float(value)
    return out


def triangle_residuals(estimates):
    """|delta_AB + delta_BC - delta_AC| over camera triples with all three reliable estimates (any orientation)."""
    directed = {}
    for (a, b), (d, _) in estimates.items():
        directed[(a, b)], directed[(b, a)] = d, -d
    cams = sorted({c for pair in estimates for c in pair})
    out = []
    for a, b, c in itertools.combinations(cams, 3):
        if (a, b) in directed and (b, c) in directed and (a, c) in directed:
            out.append(abs(directed[(a, b)] + directed[(b, c)] - directed[(a, c)]))
    return out
