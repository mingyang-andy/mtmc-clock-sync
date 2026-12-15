"""The shared filtering policy and its development fitting functions."""
from __future__ import annotations

from .evaluation import COLUMNS, load_official, evaluate_official
from .label_matching import match_boxes
from collections import Counter, defaultdict
import itertools
import os
from pathlib import Path
import shutil
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CITYFLOW = ROOT / "dataset/CityFlow"
EVALUATOR = CITYFLOW / "eval/eval.py"
METHOD = "yolo_bytetrack"
P1_GRID = list(itertools.product((0.3, 0.4, 0.5, 0.6, 0.7), (1000, 1500, 2000, 3000, 5000)))
P2_GRID = (None, 0.5, 1.0, 2.0, 3.0, 5.0)
P3_GRID = list(itertools.product((0, 2000, 4000, 8000), (0, 10, 30, 60), (0, 10, 30, 60)))
SCENE_DATA = {}
FRAME_CUT = {}         # {scene: {camera id: last kept frame}}: GT and frame counts truncated with the video


def framenum(scene):
    """{camera name: frame count} from cam_framenum, capped by FRAME_CUT (frames after a cut do not exist)."""
    counts = {l.split()[0]: int(l.split()[1]) for l in
              (CITYFLOW / "cam_framenum" / f"{scene}.txt").read_text().splitlines() if l.strip()}
    cut = FRAME_CUT.get(scene, {})
    return {c: min(n, cut.get(int(c[1:]), n)) for c, n in counts.items()}


def cut_truth(truth, cut):
    """GT rows up to each camera's last kept frame; identities left in a single camera are dropped, as in the
    official GT (only vehicles seen by >= 2 cameras are labelled)."""
    kept = truth[truth.FrameId <= truth.CameraId.map(lambda c: cut.get(int(c), 0))]
    cameras = kept.groupby("Id").CameraId.nunique()
    return kept[kept.Id.isin(cameras[cameras >= 2].index)].copy()


def roi_depth_map(path):
    import cv2  # type: ignore
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    inside = (mask >= 128).astype(np.uint8)
    return cv2.distanceTransform(inside, cv2.DIST_L2, 5), mask.shape


def load_scene(scene, namespace, tracking_root, output_dir):
    split = "train" if scene in ("S01", "S03", "S04") else "validation"
    scene_dir = CITYFLOW / split / scene
    cams, keys, gids, frames, confs, raw = [], [], [], [], [], []
    depth_maps, sizes = {}, {}
    for camera_dir in sorted(p for p in scene_dir.iterdir() if p.is_dir() and p.name.startswith("c")):
        if FRAME_CUT.get(scene, {}).get(int(camera_dir.name[1:])) == 0:
            continue
        camera = f"{split}/{scene}/{camera_dir.name}"
        cam = int(camera_dir.name[1:])
        depth_maps[cam], sizes[cam] = roi_depth_map(camera_dir / "roi.jpg")
        for line in (tracking_root / camera / METHOD / "results.txt").read_text(encoding="utf-8-sig").splitlines():
            record = line.split(",")
            if len(record) < 6:
                continue
            key = f"{camera}|{int(float(record[1]))}"
            cams.append(cam)
            keys.append(key)
            gids.append(-1)  # Association supplies global IDs after loading.
            frames.append(int(float(record[0])))
            raw.append([float(v) for v in record[2:6]])
            confs.append(float(record[6]) if len(record) > 6 else 1.0)
    raw = np.asarray(raw)
    data = {"scene": scene, "split": split, "cam": np.asarray(cams), "gid": np.asarray(gids), "frame": np.asarray(frames),
            "box": raw, "conf": np.asarray(confs)}
    uniq, data["track"] = np.unique(np.asarray(keys), return_inverse=True)
    data["track_keys"] = uniq
    add_features(data, depth_maps, sizes)
    if namespace is None:
        return data
    truth = namespace["readData"](str(CITYFLOW / "eval" / f"ground_truth_{split}.txt"))
    data["truth"] = truth[truth.CameraId.isin(sorted(depth_maps))].copy()
    if scene in FRAME_CUT:
        data["truth"] = cut_truth(data["truth"], FRAME_CUT[scene])
    add_gt_classes(data)
    from PIL import Image
    roi_dir = output_dir / "rois" / scene
    data["roi_adapted"] = []
    for cam in depth_maps:
        source, target = scene_dir / f"c{cam:03d}" / "roi.jpg", roi_dir / split / f"c{cam:03d}" / "roi.jpg"
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".roi.{os.getpid()}.tmp")    # write then rename: concurrent setups never see a torn file
        with Image.open(source) as image:
            if image.mode == "L":
                shutil.copyfile(source, partial)
            else:
                # The official evaluator needs a 2-D mask; S04 c027/c028 are stored as RGB JPEGs with near-equal
                # channels. Convert with PIL's standard luma and store losslessly (PIL reads by content).
                image.convert("L").save(partial, format="PNG")
                data["roi_adapted"].append(f"c{cam:03d}")
        os.replace(partial, target)
    data["roi_dir"] = roi_dir
    return data


def add_features(data, depth_maps, sizes):
    x, y, w, h = data["box"].T
    data["area"], data["aspect"] = w * h, w / np.maximum(h, 1e-6)
    border = np.empty(len(x))
    depth = np.empty(len(x))
    for cam, (height, width) in sizes.items():
        sel = data["cam"] == cam
        border[sel] = np.minimum.reduce([x[sel], y[sel], width - (x[sel] + w[sel]), height - (y[sel] + h[sel])])
        bx = np.clip((x[sel] + w[sel] / 2).astype(int), 0, width - 1)
        by = np.clip((y[sel] + h[sel] - 0.02 * h[sel]).astype(int), 0, height - 1)
        depth[sel] = depth_maps[cam][by, bx]
    data["border"], data["roi_depth"] = border, depth
    cx, cy, diag = x + w / 2, y + h / 2, np.sqrt(w * w + h * h)
    order = np.lexsort((data["frame"], data["track"]))
    data["order"] = order
    disp_track = np.zeros(len(data["track_keys"]))
    speed, relpos = np.zeros(len(x)), np.zeros(len(x))
    starts = np.flatnonzero(np.r_[True, np.diff(data["track"][order]) != 0])
    ends = np.r_[starts[1:], len(order)]
    for s, e in zip(starts, ends):
        idx = order[s:e]
        t = data["track"][idx[0]]
        d = np.median(diag[idx])
        disp_track[t] = np.max(np.hypot(cx[idx] - cx[idx[0]], cy[idx] - cy[idx[0]])) / max(d, 1e-6)
        if len(idx) > 1:
            step = np.hypot(np.diff(cx[idx]), np.diff(cy[idx])) / np.maximum(np.diff(data["frame"][idx]), 1) / max(d, 1e-6)
            speed[idx] = np.r_[step[0], step]
            relpos[idx] = np.arange(len(idx)) / (len(idx) - 1)
        else:
            relpos[idx] = 0.5
    data["track_disp"], data["disp"] = disp_track, disp_track[data["track"]]
    data["speed"], data["relpos"] = speed, relpos
    data["track_bounds"] = list(zip(starts, ends))


def add_gt_classes(data):
    """Per-box class (CLASSES) from IoU >= 0.5 Hungarian matching against the scene GT."""
    truth = data["truth"]
    gt_frames = defaultdict(set)
    gt_by_frame = defaultdict(list)
    for cam, gid, frame, x, y, w, h in truth[["CameraId", "Id", "FrameId", "X", "Y", "Width", "Height"]].itertuples(index=False):
        gt_frames[(cam, gid)].add(frame)
        gt_by_frame[(cam, frame)].append((gid, (x, y, x + w, y + h)))
    matched = np.full(len(data["frame"]), -1)
    by_frame = defaultdict(list)
    tlbr = np.c_[data["box"][:, :2], data["box"][:, :2] + data["box"][:, 2:]]
    for i, (cam, frame) in enumerate(zip(data["cam"], data["frame"])):
        by_frame[(cam, frame)].append(i)
    for key, idx in by_frame.items():
        truths = gt_by_frame.get(key, [])
        for pi, gi in match_boxes(tlbr[idx], [t[1] for t in truths]):
            matched[idx[pi]] = truths[gi][0]
    data["matched"] = matched
    cls = np.empty(len(matched), dtype=object)
    nontarget = np.zeros(len(data["track_keys"]), dtype=bool)
    for s, e in data["track_bounds"]:
        idx = data["order"][s:e]
        counts = Counter(matched[idx][matched[idx] >= 0].tolist())
        if not counts:
            cls[idx] = "nontarget"
            nontarget[data["track"][idx[0]]] = True
            continue
        x = counts.most_common(1)[0][0]
        cam = data["cam"][idx[0]]
        frames = gt_frames[(cam, x)]
        first, last = min(frames), max(frames)
        for i in idx:
            f = data["frame"][i]
            if matched[i] == x:
                cls[i] = "keep"
            elif matched[i] >= 0:
                cls[i] = "id_mismatch"
            elif f < first:
                cls[i] = "head"
            elif f > last:
                cls[i] = "tail"
            elif f not in frames:
                cls[i] = "gap"
            else:
                cls[i] = "loc"
    data["cls"] = cls
    data["track_nontarget"] = nontarget


def with_mapping(data, mapping):
    """A loaded scene with global IDs taken from another association mapping over the same tracklets."""
    gid_per_track = np.array([int(mapping[key]) for key in data["track_keys"]])
    return dict(data, gid=gid_per_track[data["track"]])
NAMESPACE = None


def official():
    global NAMESPACE
    if NAMESPACE is None:
        NAMESPACE = load_official(EVALUATOR)[0]
    return NAMESPACE


def evaluate(data, mask, boxes=None):
    import pandas as pd
    boxes = data["box"] if boxes is None else boxes
    sel = np.flatnonzero(mask)
    rounded = np.rint(boxes[sel]).astype(np.int64)     # Python round() on these floats == np.rint (banker's rounding)
    frame = np.c_[data["cam"][sel], data["gid"][sel], data["frame"][sel], rounded, -np.ones((len(sel), 2), dtype=np.int64)]
    frame = frame[(rounded[:, 2] > 0) & (rounded[:, 3] > 0)]
    prediction = pd.DataFrame(frame, columns=COLUMNS).astype("int64")
    metrics, _ = evaluate_official(official(), data["truth"], prediction, data["split"], data["roi_dir"], EVALUATOR)
    return {k: (None if metrics[k] is None else float(metrics[k])) for k in ("idf1", "idp", "idr")}


def trim_mask(data, base, fails):
    """Drop contiguous head and tail runs (among boxes kept by ``base``) where ``fails`` is True."""
    keep = base.copy()
    for s, e in data["track_bounds"]:
        idx = data["order"][s:e]
        idx = idx[base[idx]]
        lo, hi = 0, len(idx)
        while lo < hi and fails[idx[lo]]:
            keep[idx[lo]] = False
            lo += 1
        while hi > lo and fails[idx[hi - 1]]:
            keep[idx[hi - 1]] = False
            hi -= 1
    return keep


def calibrated(data, corr):
    x, y, w, h = data["box"].T
    dx, dy, sw, sh = corr
    cx, cy = x + w / 2 + dx * w, y + h / 2 + dy * h
    nw, nh = w * np.exp(sw), h * np.exp(sh)
    return np.c_[cx - nw / 2, cy - nh / 2, nw, nh]


def policy_mask(data, kind, params):
    """kind: base | gt (A1 classes to drop) | stack (dict with optional p1, p2, p3, p3b, p4)."""
    if kind == "base":
        return np.ones(len(data["frame"]), dtype=bool), None
    if kind == "gt":
        return ~np.isin(data["cls"], list(params)), None
    p = dict(params)
    mask = np.ones(len(data["frame"]), dtype=bool)
    if p.get("p1"):
        c, a = p["p1"]
        mask &= (data["conf"] >= c) & (data["area"] >= a)
    if p.get("p2") is not None:
        mask &= data["disp"] >= p["p2"]
    if p.get("p3"):
        a_t, b_t, r_t = p["p3"]
        fails = (data["area"] < a_t) | (data["border"] < b_t) | (data["roi_depth"] < r_t)
        mask = trim_mask(data, mask, fails)
    if p.get("p3b"):
        coef, intercept, mean, scale = (np.asarray(v) for v in p["p3b"])
        prob = 1 / (1 + np.exp(-(((feature_matrix(data) - mean) / scale) @ coef + intercept)))
        mask = trim_mask(data, mask, prob < 0.5)
    boxes = calibrated(data, p["p4"]) if p.get("p4") else None
    return mask, boxes


def feature_matrix(data):
    return np.c_[np.log(np.maximum(data["area"], 1)), data["aspect"], data["conf"], data["border"],
                 data["roi_depth"], data["relpos"], data["speed"]]


def fit_classifier(dev):
    from sklearn.linear_model import LogisticRegression
    xs, ys = [], []
    for data in dev:
        sel = np.isin(data["cls"], ["keep", "head", "tail"])
        xs.append(feature_matrix(data)[sel])
        ys.append(data["cls"][sel] == "keep")
    x, y = np.concatenate(xs), np.concatenate(ys)
    mean, scale = x.mean(0), x.std(0) + 1e-9
    model = LogisticRegression(max_iter=1000).fit((x - mean) / scale, y)
    return [model.coef_[0].tolist(), float(model.intercept_[0]), mean.tolist(), scale.tolist()]


def fit_calibration(dev):
    """Median (dx/w, dy/h, log sw, log sh) of predicted boxes vs IoU >= 0.3 Hungarian-matched GT boxes."""
    rows = []
    for data in dev:
        gt_by_frame = defaultdict(list)
        for cam, frame, x, y, w, h in data["truth"][["CameraId", "FrameId", "X", "Y", "Width", "Height"]].itertuples(index=False):
            gt_by_frame[(cam, frame)].append((x, y, w, h))
        by_frame = defaultdict(list)
        for i, (cam, frame) in enumerate(zip(data["cam"], data["frame"])):
            by_frame[(cam, frame)].append(i)
        for key, idx in by_frame.items():
            gts = gt_by_frame.get(key, [])
            if not gts:
                continue
            p = data["box"][idx]
            g = np.asarray(gts, dtype=float)
            for pi, gi in match_boxes(np.c_[p[:, :2], p[:, :2] + p[:, 2:]], np.c_[g[:, :2], g[:, :2] + g[:, 2:]], 0.3):
                (x, y, w, h), (gx, gy, gw, gh) = p[pi], g[gi]
                rows.append(((gx + gw / 2 - x - w / 2) / w, (gy + gh / 2 - y - h / 2) / h, np.log(gw / w), np.log(gh / h)))
    return np.median(np.asarray(rows), axis=0).tolist(), len(rows)


def deep_tuple(v):
    return tuple(deep_tuple(x) for x in v) if isinstance(v, (list, tuple)) else v


def freeze(p):
    return tuple(sorted((k, deep_tuple(v)) for k, v in p.items()))
