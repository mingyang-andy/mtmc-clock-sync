"""Camera link model adapted to score-ranked partner cameras and shared descriptors."""
from __future__ import annotations

from collections import Counter, defaultdict
import numpy as np
from . import geometry_linking as gl
from . import kinematic_transit as kt
from . import output_policy as op
from . import pseudo_positive_gate as pg
from . import transit_links as tl
from . import transit_physics as tp
from . import transit_transfer as tt

DIR_BANDWIDTH, POS_BANDWIDTH, MIN_CLUSTER, ZONE_SHARE = 0.5, 0.08, 5, 0.8
MIN_DURATION, MIN_DISPLACEMENT, PREMATCH_SIM = 2.0, 0.1, 0.50
ALPHA, BETA, GAMMA_VAR, VAR_UNIT = 0.7, 0.3, 0.1, 10.0
HORIZON, KDE_RHO = 60.0, 0.001
KS, EPSILONS, MODES = (1, 2, 3), (0.1, 0.2, 0.3), ("soft", "hard")
HARD, SOFT = -10.0, 0.1
PRE = {}


def cluster_zones(points, is_entry):
    """Labels per point (-1 = no zone) and zone kinds {label: 'entry'|'exit'} from [x, y, dx, dy] rows."""
    from sklearn.cluster import MeanShift
    labels = np.full(len(points), -1)
    kinds, next_label = {}, 0
    if len(points) < MIN_CLUSTER:
        return labels, kinds
    directions = MeanShift(bandwidth=DIR_BANDWIDTH).fit_predict(points[:, 2:4])
    for d in np.unique(directions):
        idx = np.flatnonzero(directions == d)
        if len(idx) < MIN_CLUSTER:
            continue
        positions = MeanShift(bandwidth=POS_BANDWIDTH).fit_predict(points[idx, :2])
        for p in np.unique(positions):
            members = idx[positions == p]
            if len(members) < MIN_CLUSTER:
                continue
            share = is_entry[members].mean()
            kind = "entry" if share > ZONE_SHARE else "exit" if 1 - share > ZONE_SHARE else None
            if kind:
                labels[members] = next_label
                kinds[next_label] = kind
                next_label += 1
    return labels, kinds


def zone_score(cos_distances, gaps):
    """Lin et al. eq. 4 with time variance in units of VAR_UNIT seconds."""
    return -ALPHA * float(np.mean(cos_distances)) + BETA * len(gaps) - GAMMA_VAR * float(np.var(np.asarray(gaps) / VAR_UNIT))


def greedy_pairs(candidates, s, threshold):
    """One-to-one greedy matching of (a, b) candidates by s, descending, s >= threshold."""
    used_a, used_b, out = set(), set(), []
    for a, b in sorted(candidates, key=lambda p: -s[p]):
        if s[a, b] < threshold or a in used_a or b in used_b:
            continue
        used_a.add(a)
        used_b.add(b)
        out.append((a, b))
    return out


def select_links(candidate_links, k):
    """Top-k partner cameras per source camera by score: {(A, B): link}."""
    by_source = defaultdict(list)
    for (a, b), link in candidate_links.items():
        by_source[a].append((link["score"], b))
    out = {}
    for a, rows in by_source.items():
        for _, b in sorted(rows, reverse=True)[:k]:
            out[(a, b)] = candidate_links[(a, b)]
    return out


def classify_transits(transits, links, cams, exit_zone, entry_zone, kdes):
    """{(a, b): weight} compatible and a set of conflicting transit candidates."""
    compatible, conflict = {}, set()
    for (a, b), gap in transits.items():
        link = links.get((cams[a], cams[b]))
        if link is not None and exit_zone[a] == link["exit_zone"] and entry_zone[b] == link["entry_zone"]:
            density = float(kdes[(cams[a], cams[b])][0](gap)[0])
            if density >= KDE_RHO:
                compatible[(a, b)] = density / kdes[(cams[a], cams[b])][1]
                continue
        conflict.add((a, b))
    return compatible, conflict


def clm_similarity(s, compatible, conflict, eps, mode):
    out = s.copy()
    for (a, b), w in compatible.items():
        out[a, b] += eps * w
        out[b, a] += eps * w
    for a, b in conflict:
        if mode == "hard":
            out[a, b] = out[b, a] = HARD
        else:
            out[a, b] -= SOFT
            out[b, a] -= SOFT
    return out


def scene_clm(scene, sync):
    """Zones, pre-matches, candidate links and transit candidates for one scene and time source."""
    sc = gl.SCENES[scene]
    tracklets, keys, s = sc["tracklets"], sc["keys"], sc["s"]
    cams = np.array([t.camera.split("/")[-1] for t in tracklets])
    start_cut, end_cut = tt.truncation(tracklets, op.framenum(scene))
    exit_f, entry_f = tl.descriptors(tracklets, tl.image_sizes(scene, tracklets))
    exit_f, entry_f = exit_f.copy(), entry_f.copy()
    exit_f[:, 2:] /= tl.DIR_WEIGHT
    entry_f[:, 2:] /= tl.DIR_WEIGHT
    exit_zone = np.array([None] * len(keys), dtype=object)
    entry_zone = np.array([None] * len(keys), dtype=object)
    zone_count = Counter()
    for cam in sorted(set(cams)):
        ex = np.flatnonzero((cams == cam) & ~end_cut)
        en = np.flatnonzero((cams == cam) & ~start_cut)
        points = np.r_[exit_f[ex], entry_f[en]]
        is_entry = np.r_[np.zeros(len(ex), bool), np.ones(len(en), bool)]
        labels, kinds = cluster_zones(points, is_entry)
        zone_count[cam] = len(kinds)
        for row, i in enumerate(ex):
            if labels[row] >= 0 and kinds[labels[row]] == "exit":
                exit_zone[i] = (cam, int(labels[row]))
        for row, i in enumerate(en):
            r = len(ex) + row
            if labels[r] >= 0 and kinds[labels[r]] == "entry":
                entry_zone[i] = (cam, int(labels[r]))
    # times (dataset or drift-corrected), as for the kinematic module
    if sync == "drift":
        pg.TIME_FUNC[scene] = kt.make_time_func(PRE[(scene, "curves")])
    try:
        ground = pg.ground_tracks(tracklets, kt.split_of(scene), scene)
    finally:
        pg.TIME_FUNC.pop(scene, None)
    metric = tp.metric_tracks(ground)
    begins = np.array([metric[k][0].min() if len(metric[k][0]) else np.nan for k in keys])
    finishes = np.array([metric[k][0].max() if len(metric[k][0]) else np.nan for k in keys])
    moved = np.array([np.linalg.norm(exit_f[i, :2] - entry_f[i, :2]) for i in range(len(keys))])
    confident = (finishes - begins >= MIN_DURATION) & (moved >= MIN_DISPLACEMENT)
    transits = {}
    for a in np.flatnonzero(~end_cut):
        gaps = begins - finishes[a]
        for b in np.flatnonzero((cams != cams[a]) & ~start_cut & (gaps > 0) & (gaps <= HORIZON)):
            transits[(int(a), int(b))] = float(gaps[b])
    candidates = defaultdict(list)
    for (a, b) in transits:
        if confident[a] and confident[b] and exit_zone[a] is not None and entry_zone[b] is not None:
            candidates[(cams[a], cams[b])].append((a, b))
    prematched, candidate_links = [], {}
    for pair, rows in candidates.items():
        matched = greedy_pairs(rows, s, PREMATCH_SIM)
        prematched += matched
        by_zone = defaultdict(list)
        for a, b in matched:
            by_zone[(exit_zone[a], entry_zone[b])].append((a, b))
        best = None
        for (u, v), members in by_zone.items():
            if len(members) < 2:
                continue
            score = zone_score([1 - s[a, b] for a, b in members], [transits[p] for p in members])
            if best is None or score > best["score"]:
                best = {"score": score, "exit_zone": u, "entry_zone": v, "gaps": [transits[p] for p in members]}
        if best is not None:
            candidate_links[pair] = best
    kdes = {pair: fit_kde(link["gaps"]) for pair, link in candidate_links.items()}
    by_k = {}
    for k in KS:
        links = select_links(candidate_links, k)
        by_k[k] = (links, *classify_transits(transits, links, cams, exit_zone, entry_zone, kdes))
    return {"zones": dict(zone_count), "prematched": prematched, "candidate_links": candidate_links, "by_k": by_k,
            "transits": transits, "cams": cams, "exit_zone": exit_zone, "entry_zone": entry_zone, "kdes": kdes}


def fit_kde(gaps):
    """(Gaussian KDE of the gaps, its peak density on [0, HORIZON]); identical gaps are spread by +-0.05 s."""
    from scipy.stats import gaussian_kde
    gaps = np.asarray(gaps, dtype=float)
    if np.ptp(gaps) < 1e-6:
        gaps = gaps + np.linspace(-0.05, 0.05, len(gaps))
    kde = gaussian_kde(gaps)
    return kde, float(kde(np.linspace(0, HORIZON, 601)).max())
