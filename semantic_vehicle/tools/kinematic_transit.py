"""Window synchronization, verification diagnostic, transit prior and final linking."""
from __future__ import annotations

from collections import defaultdict
import itertools
import numpy as np
from . import association_variants as av
from . import geometry_linking as gl
from . import output_policy as op
from . import pseudo_positive_gate as pg
from . import time_sync as ts
from . import transit_physics as tp
from . import transit_transfer as tt

DEV, TEST = ("S01", "S03", "S04"), ("S02", "S05")
WINDOW_STEPS, HOP_STEPS, WINDOW_MIN_PEAK = 300, 150, 3
G_DIST, G_GATE = 6.0, 0.2
HORIZON, SIGMA_LOG_R, R_RANGE, IMPLAUSIBLE = 60.0, 0.7, (0.25, 8.0), 0.1
BETAS, GAMMAS = (0.0, 0.1, 0.2, 0.3), (0.0, 0.1)
RULE_TRIANGLE, RULE_SHARE, RULE_STEP = 1.0, 0.5, 1.0     # verified-sync rule, fixed a priori
PRE = {}


def split_of(scene):
    return gl.SPLITS.get(scene, "train" if scene in DEV else "validation")      # S06: "test" via gl.SPLITS


def components(edges, cameras):
    parent = {c: c for c in cameras}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c
    for a, b in edges:
        parent[find(a)] = find(b)
    groups = defaultdict(list)
    for c in cameras:
        groups[find(c)].append(c)
    return list(groups.values())


def solve_window(cameras, estimates, gauge="median"):
    """Corrections for one window: weighted least squares per component, then minus the component median (or mean,
    an ablation); cameras without a reliable pair in this window are None."""
    if not estimates:
        return {c: None for c in cameras}
    raw = ts.solve_offsets(cameras, estimates)
    out = {c: None for c in cameras}
    involved = {c for pair in estimates for c in pair}
    centre = np.median if gauge == "median" else np.mean
    for group in components(list(estimates), cameras):
        members = [c for c in group if c in involved]
        if not members:
            continue
        reference = float(centre([raw[c] for c in members]))
        for c in members:
            out[c] = raw[c] - reference
    return out


def correction_curves(centres, per_window, cameras):
    """{camera: (centres, values)} with gaps interpolated linearly and ends held; cameras never estimated -> zeros."""
    curves = {}
    for cam in cameras:
        values = np.array([np.nan if w.get(cam) is None else w[cam] for w in per_window], dtype=float)
        valid = ~np.isnan(values)
        if not valid.any():
            continue
        curves[cam] = (np.asarray(centres, dtype=float), np.interp(centres, np.asarray(centres)[valid], values[valid]))
    return curves


def make_time_func(curves):
    def correct(cam, t):
        if cam not in curves:
            return t
        centres, values = curves[cam]
        return t + np.interp(t, centres, values)
    return correct


def estimate_drift(scene, tracklets, keys, window_steps=WINDOW_STEPS, hop_steps=HOP_STEPS, gauge="median"):
    """Window offsets for every overlapping camera pair and the resulting correction curves (GT-free).
    A window longer than the scene gives one constant offset per camera (the constant-offset ablation)."""
    cams = np.array([t.camera.split("/")[-1] for t in tracklets])
    saved_override = pg.TIME_FUNC.pop(scene, None)
    try:
        points = ts.camera_points(tp.metric_tracks(pg.ground_tracks(tracklets, split_of(scene), scene)), keys, cams)
    finally:
        if saved_override is not None:
            pg.TIME_FUNC[scene] = saved_override
    pairs = [(a, b) for a, b in itertools.combinations(sorted(points), 2)
             if ts.overlap_points(points[a], points[b]) >= ts.MIN_OVERLAP_POINTS]
    lo = min(p["step"].min() for p in points.values())
    hi = max(p["step"].max() for p in points.values())
    starts = list(range(int(lo), int(max(hi - window_steps, lo) + 1), hop_steps))
    previous, ts.MIN_PEAK = ts.MIN_PEAK, WINDOW_MIN_PEAK
    try:
        windows = []
        for s0 in starts:
            estimates = {}
            for a, b in pairs:
                mask = (points[a]["step"] >= s0) & (points[a]["step"] < s0 + window_steps)
                delta, peak, _ = ts.scan(points[a], points[b], mask)
                if delta is not None:
                    estimates[(a, b)] = (delta, peak)
            windows.append(estimates)
    finally:
        ts.MIN_PEAK = previous
    cameras = sorted(points)
    per_window = [solve_window(cameras, w, gauge) for w in windows]
    centres = [(s0 + window_steps / 2) / 10.0 for s0 in starts]
    curves = correction_curves(centres, per_window, cameras)
    triangles = [r for w in windows for r in ts.triangle_residuals(w)]
    return {"pairs": [f"{a}-{b}" for a, b in pairs], "centres": centres,
            "windows": [{f"{a}-{b}": d for (a, b), (d, _) in w.items()} for w in windows],
            "curves": {c: v.tolist() for c, (_, v) in curves.items()}, "triangle_residuals": triangles}, curves


def verified_cameras(info):
    """GT-free verified-sync rule on stage-1 output ({"windows": [{"a-b": delta}], "curves": {camera: values at the
    window centres}}): a camera keeps its correction when, among the windows where it has a pair estimate, at least
    RULE_SHARE contain a closed triangle through it with residual <= RULE_TRIANGLE s, and the median change of its
    correction between consecutive estimated windows is <= RULE_STEP s. {camera: {share, median_step, keep}}."""
    windows = []
    for w in info["windows"]:
        directed = {}
        for key, d in w.items():
            a, b = key.split("-")
            directed[(a, b)], directed[(b, a)] = d, -d
        windows.append(directed)
    out = {}
    for cam, values in info["curves"].items():
        estimated = [i for i, d in enumerate(windows) if any(a == cam for a, _ in d)]
        if not estimated:
            continue
        verified = 0
        for i in estimated:
            d = windows[i]
            partners = sorted({b for a, b in d if a == cam})
            if any((x, y) in d and abs(d[(cam, x)] + d[(x, y)] - d[(cam, y)]) <= RULE_TRIANGLE
                   for x in partners for y in partners if x != y):
                verified += 1
        steps = np.abs(np.diff([values[i] for i in estimated]))
        share, step = verified / len(estimated), float(np.median(steps)) if len(steps) else 0.0
        out[cam] = {"share": share, "median_step": step, "keep": bool(share >= RULE_SHARE and step <= RULE_STEP)}
    return out


def rule_curves(info, curves):
    """The drift curves the verified-sync rule keeps (dropped cameras run on dataset time)."""
    keep = verified_cameras(info)
    return {c: v for c, v in curves.items() if keep.get(c, {}).get("keep", False)}


def kinematic_score(feature, sigma=SIGMA_LOG_R, terms="both"):
    """Heading x travel-time plausibility; terms 'heading' / 'time' keep one factor (ablations)."""
    cos_a, cos_b, r = feature
    heading = max(0.0, min(cos_a, cos_b))
    if terms == "heading":
        return heading
    if not (R_RANGE[0] <= r <= R_RANGE[1]):
        return 0.0
    timing = float(np.exp(-np.log(r) ** 2 / (2 * sigma ** 2)))
    return timing if terms == "time" else heading * timing


def link_similarity(s, kin, beta, gamma, conflict="soft"):
    """s + beta * k on transit pairs with valid states; minus gamma where k < IMPLAUSIBLE (or -10 with conflict='hard',
    an ablation); other pairs unchanged."""
    out = s.copy()
    for (a, b), k in kin.items():
        if conflict == "hard" and k < IMPLAUSIBLE:
            out[a, b] = out[b, a] = -10.0
            continue
        delta = beta * k - (gamma if k < IMPLAUSIBLE else 0.0)
        out[a, b] += delta
        out[b, a] += delta
    return out


def scene_inputs(scene, sync, horizon=HORIZON, sigma=SIGMA_LOG_R, terms="both", curves=None, features=None):
    """(must-link pairs, kinematic scores {(a, b): k}) for one scene and time source (drift: PRE curves unless given);
    a dict passed as features receives {(a, b): (gap, cos_a, cos_b, r)} of the scored pairs (figures)."""
    sc = gl.SCENES[scene]
    tracklets, keys = sc["tracklets"], sc["keys"]
    cams = np.array([t.camera.split("/")[-1] for t in tracklets])
    if sync == "drift":
        pg.TIME_FUNC[scene] = make_time_func(PRE[(scene, "curves")] if curves is None else curves)
    else:
        pg.TIME_FUNC.pop(scene, None)
    try:
        ground = pg.ground_tracks(tracklets, split_of(scene), scene)
    finally:
        pg.TIME_FUNC.pop(scene, None)
    cameras = {k: t.camera for k, t in zip(keys, tracklets)}
    index = {k: i for i, k in enumerate(keys)}
    distances = pg.geo_distances(ground, cameras)
    pairs = pg.geo_pairs(distances, cameras, G_DIST)
    must = [(index[a], index[b]) for a, b in sorted(pairs, key=lambda p: (distances[p], p))]
    tracks = tp.metric_tracks(ground)
    start_cut, end_cut = tt.truncation(tracklets, op.framenum(scene))
    exits = [None if end_cut[i] else tp.state(*tracks[k], "exit") for i, k in enumerate(keys)]
    entries = [None if start_cut[i] else tp.state(*tracks[k], "entry") for i, k in enumerate(keys)]
    begins = np.array([tracks[k][0].min() if len(tracks[k][0]) else np.nan for k in keys])
    finishes = np.array([tracks[k][0].max() if len(tracks[k][0]) else np.nan for k in keys])
    kin = {}
    for a in range(len(keys)):
        if exits[a] is None:
            continue
        gaps = begins - finishes[a]
        for b in np.flatnonzero((cams != cams[a]) & (gaps > 0) & (gaps <= horizon)):
            if entries[b] is not None:
                physics = tp.pair_physics(exits[a], entries[b], gaps[b])
                kin[(a, int(b))] = kinematic_score(physics, sigma, terms)
                if features is not None:
                    features[(a, int(b))] = (float(gaps[b]), *physics)
    return must, kin


def mappings(scene, must, s_link, thresholds, neg=None):
    """Current-best linking (repair + G must-links + average linkage) with a separate linkage similarity;
    neg: optional cluster-level cannot-links {i: {j}}."""
    neg = neg or {}
    sc = gl.SCENES[scene]
    tracklets, s = sc["tracklets"], sc["s"]
    out = {}

    def base_for(t):
        uf = av.repaired(tracklets, list(sc["e"]), sc["kwargs"], t)
        gl.apply_must_links(uf, sc["cam_bits"], must, neg, G_GATE, s)
        return uf
    low = [t for t in thresholds if t <= av.REPAIR_FLOOR]
    if low:
        base = base_for(av.REPAIR_FLOOR)
        merges = gl.merge_sequence_cl(av.replay(base, [], 0), sc["cam_bits"], s_link, min(low), neg)
        for t in low:
            out[t] = gl.am._mapping_from_components(tracklets, av.replay(base, merges, t))
    for t in (t for t in thresholds if t > av.REPAIR_FLOOR):
        base = base_for(t)
        merges = gl.merge_sequence_cl(av.replay(base, [], 0), sc["cam_bits"], s_link, t, neg)
        out[t] = gl.am._mapping_from_components(tracklets, av.replay(base, merges, t))
    return {t: {f"{c}|{i}": g for (c, i), g in m.items()} for t, m in out.items()}
