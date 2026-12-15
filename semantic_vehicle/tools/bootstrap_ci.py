"""Official evaluation and paired, fixed-assignment identity bootstrap."""
from __future__ import annotations

import numpy as np
from . import output_policy as op

N_RESAMPLES, SEED, TOLERANCE = 1000, 20261023, 1e-9


def identity_units(df_map):
    """({gt id: (idtp, idfn, idfp)}, fp of predictions overlapping no GT identity) from motmetrics' global ID
    assignment. An unassigned prediction that overlaps GT identities (an identity fragment) is attached to the GT
    identity it shares most matched frames with (pre-run amendment: fragments resample with their vehicle)."""
    from motmetrics.metrics import extract_counts_from_df_map, id_global_assignment
    ocs, hcs, tps = extract_counts_from_df_map(df_map)
    oids, hids = sorted(ocs), sorted(hcs)
    no = len(oids)
    a = id_global_assignment(df_map)
    units, false_tracks = {}, 0.0
    best = {}
    for (oid, hid), ex in tps.items():
        if ex > best.get(hid, (0, None))[0] or (ex == best.get(hid, (0, None))[0] and ex > 0 and oid < best[hid][1]):
            best[hid] = (ex, oid)
    fragments = []
    for r, c in zip(a["rids"], a["cids"]):
        fn, fp = float(a["fnmatrix"][r, c]), float(a["fpmatrix"][r, c])
        if r < no:
            units[oids[r]] = [float(ocs[oids[r]]) - fn, fn, fp]
        elif fp > 0:
            fragments.append((hids[c], fp))
    for hid, fp in fragments:
        if hid in best:
            units[best[hid][1]][2] += fp
        else:
            false_tracks += fp
    return {k: tuple(v) for k, v in units.items()}, false_tracks


def idf1(idtp, idfn, idfp):
    denominator = 2 * idtp + idfp + idfn
    return 2 * idtp / denominator if denominator else 0.0


def units_idf1(units, false_tracks, ids=None):
    rows = np.array([units[i] for i in (ids if ids is not None else sorted(units))]) if units else np.zeros((0, 3))
    tp, fn, fp = rows.sum(axis=0) if len(rows) else (0.0, 0.0, 0.0)
    return idf1(tp, fn, fp + false_tracks)


def paired_bootstrap(tables, scenes, methods, n, seed):
    """{method: array (n, len(scenes))} of IDF1 under paired, scene-stratified resampling of GT identities.
    tables[scene][method] = (units, false_tracks); all methods of a scene share the same GT identities."""
    out = {m: np.zeros((n, len(scenes))) for m in methods}
    for j, scene in enumerate(scenes):
        ids = sorted(tables[scene][methods[0]][0])
        if any(sorted(tables[scene][m][0]) != ids for m in methods):
            raise ValueError(f"{scene}: methods do not share the GT identities")
        arrays = {m: np.array([tables[scene][m][0][i] for i in ids]) for m in methods}
        rng = np.random.default_rng([seed, int(scene[1:])])
        for b in range(n):
            pick = rng.integers(0, len(ids), len(ids))
            for m in methods:
                tp, fn, fp = arrays[m][pick].sum(axis=0)
                out[m][b, j] = idf1(tp, fn, fp + tables[scene][m][1])
    return out


def interval(samples):
    return {"ci95": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))], "se": float(np.std(samples, ddof=1))}


def decomposed(scene, mapping, policy):
    """Official metrics and identity units for one output (official filters and accumulator, unchanged)."""
    import motmetrics as mm
    import pandas as pd
    from .evaluation import evaluate_official, official_filters
    data = op.with_mapping(op.SCENE_DATA[scene], mapping)
    mask, boxes = op.policy_mask(data, "stack", policy)
    sel = np.flatnonzero(mask)
    rounded = np.rint(boxes[sel]).astype(np.int64)
    frame = np.c_[data["cam"][sel], data["gid"][sel], data["frame"][sel], rounded, -np.ones((len(sel), 2), dtype=np.int64)]
    frame = frame[(rounded[:, 2] > 0) & (rounded[:, 3] > 0)]
    prediction = pd.DataFrame(frame, columns=op.COLUMNS).astype("int64")
    truth = data["truth"]
    official, _ = evaluate_official(op.official(), truth, prediction, data["split"], data["roi_dir"], op.EVALUATOR)
    filters = official_filters(op.official(), op.EVALUATOR)
    pred = filters["removeOutliersROI"](prediction.copy(), dstype=data["split"], roidir=str(data["roi_dir"]))
    pred = filters["removeRepetition"](filters["removeOutliersSingleCam"](pred))
    gts, ts = truth.copy(), pred
    gtds, tsds, offset = [], [], 0                  # the official compare_dataframes_mtmc construction
    tscams = ts["CameraId"].drop_duplicates().tolist()
    for k in sorted(gts["CameraId"].drop_duplicates().tolist()):
        gtd = gts.query("CameraId == %d" % k)[["FrameId", "Id", "X", "Y", "Width", "Height"]]
        mfid = gtd["FrameId"].max()
        gtd["FrameId"] += offset
        gtds.append(gtd.set_index(["FrameId", "Id"]))
        if k in tscams:
            tsd = ts.query("CameraId == %d" % k)[["FrameId", "Id", "X", "Y", "Width", "Height"]]
            mfid = max(mfid, tsd["FrameId"].max())
            tsd["FrameId"] += offset
            tsds.append(tsd.set_index(["FrameId", "Id"]))
        offset += mfid
    acc = mm.utils.compare_to_groundtruth(pd.concat(gtds), pd.concat(tsds), "iou")
    units, false_tracks = identity_units(mm.metrics.events_to_df_map(acc.events))
    return {k: float(official[k]) for k in ("idf1", "idtp", "idfp", "idfn")}, units, false_tracks
