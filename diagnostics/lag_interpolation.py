"""Compare timing rules on matched vehicle pairs using CityFlowV2 identity labels."""

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def project(calibration, xy):
    """Project undistorted box bottom centers to latitude and longitude."""
    meta = {}
    for line in calibration.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, text = line.split(":", 1)
            if key in ("Homography matrix", "Intrinsic parameter matrix", "Distortion coefficients"):
                meta[key] = np.array([[float(q) for q in row.split()] for row in text.split(";")])
    if "Intrinsic parameter matrix" in meta:
        intrinsic = meta["Intrinsic parameter matrix"]
        xy = cv2.undistortPoints(
            xy.reshape(-1, 1, 2), intrinsic, meta["Distortion coefficients"][0], P=intrinsic,
        ).reshape(-1, 2)
    p = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(meta["Homography matrix"]).T
    return p[:, :2] / p[:, 2:3]


def matches(pred, truth):
    """Maximize the number of IoU >= 0.5 pairs, then their summed IoU."""
    hi = np.minimum(pred[:, None, 2:], truth[None, :, 2:])
    lo = np.maximum(pred[:, None, :2], truth[None, :, :2])
    inter = np.maximum(hi - lo, 0).prod(axis=-1)
    pred_area = (pred[:, 2:] - pred[:, :2]).prod(axis=1)
    true_area = (truth[:, 2:] - truth[:, :2]).prod(axis=1)
    iou = inter / np.maximum(1e-12, pred_area[:, None] + true_area[None, :] - inter)
    valid = iou >= 0.5
    rows, cols = linear_sum_assignment(-valid.astype(float) * (min(iou.shape) + 1 + iou))
    return [(i, j) for i, j in zip(rows, cols) if valid[i, j]]


def observations(scene, cityflow, tracking, features):
    split = "train" if scene in ("S01", "S03", "S04") else "validation"
    timestamps = cityflow / "cam_timestamp" / f"{scene}.txt"
    offsets = dict(line.split() for line in timestamps.read_text(encoding="utf-8").splitlines() if line.strip())
    with np.load(features / f"{scene}.npz", allow_pickle=False) as archive:
        keys = set(archive.files)

    gt = defaultdict(list)
    cameras = {int(cam[1:]) for cam in offsets}
    with (cityflow / "eval" / f"ground_truth_{split}.txt").open(encoding="utf-8") as rows:
        for line in rows:
            if not line.strip():
                continue
            cam, identity, frame, x, y, w, h = map(int, line.split()[:7])
            if cam in cameras:
                gt[cam, frame].append((identity, x, y, x + w, y + h))

    obs = defaultdict(list)
    hits = defaultdict(list)
    for cam, start in offsets.items():
        prefix = f"{split}/{scene}/{cam}"
        path = tracking / prefix / "yolo_bytetrack" / "results.txt"
        if path.stat().st_size == 0:
            continue
        detections = np.loadtxt(path, delimiter=",", ndmin=2)
        if not detections.size:
            continue
        x, y, w, h = detections[:, 2:6].T
        pts = project(cityflow / prefix / "calibration.txt", np.c_[x + w / 2, y + h])
        boxes = np.c_[x, y, x + w, y + h]
        fps = 8 if cam == "c015" else 10
        times = np.rint((detections[:, 0] - 1) * (10 / fps) + float(start) * 10) / 10
        ids = [f"{prefix}|{int(i)}" for i in detections[:, 1]]
        by_frame = defaultdict(list)
        for j, key in enumerate(ids):
            by_frame[int(detections[j, 0])].append(j)
            if key in keys:
                obs[key].append((times[j], *pts[j]))
        for frame, idx in by_frame.items():
            truth = np.asarray(gt[int(cam[1:]), frame])
            if truth.size:
                for j, k in matches(boxes[idx], truth[:, 1:]):
                    hits[ids[idx[j]]].append(int(truth[k, 0]))
    if not obs:
        raise ValueError(f"{scene}: no tracklets matched the feature archive keys")
    return obs, hits


def group_tracks(obs, hits):
    ref = np.array([v[1:] for track in obs.values() for v in track]).mean(axis=0)
    scale = 111320 * np.array([1, np.cos(np.deg2rad(ref[0]))])
    groups = defaultdict(list)
    for key, track in obs.items():
        if len(hits[key]) < 3:
            continue
        identity, count = Counter(hits[key]).most_common(1)[0]
        if count >= 0.9 * len(hits[key]):
            v = np.array(sorted(track))
            cam = key.split("|")[0].split("/")[-1]
            groups[identity].append((cam, v[:, 0], (v[:, 1:] - ref) * scale))
    return groups


def compare(scene, timing, obs, hits):
    centres = np.asarray(timing["centres"])

    def correct(cam, t):
        curve = timing["curves"].get(cam)
        if curve is None:
            return np.full(3, t)
        # Centers are sorted, so argmin takes the earlier center on an exact tie.
        return np.array([t, t + np.interp(t, centres, curve), t + curve[np.argmin(abs(t - centres))]])

    rows = []
    for group in group_tracks(obs, hits).values():
        for (a, t, x), (b, u, y) in itertools.permutations(group, 2):
            if a == b or len(u) < 3 or not 0 < u[0] - t[-1] <= 60:
                continue
            distances = np.linalg.norm(x - np.median(y[:3], axis=0), axis=1)
            k = np.argmin(distances)
            if distances[k] < 5:
                rows.append(abs(correct(b, u[0]) - correct(a, t[k])))

    errors = np.asarray(rows).reshape(-1, 3)
    signs = np.sign(np.round(errors[:, 1] - errors[:, 2], 8))
    return {
        "scene": scene,
        "n_pairs": len(rows),
        "n_tracks": len(obs),
        "model_order": ["nominal", "linear", "nearest_centre_earlier_on_tie"],
        "median_absolute_lag_s": np.median(errors, axis=0).tolist() if rows else None,
        "mean_absolute_lag_s": np.mean(errors, axis=0).tolist() if rows else None,
        "smaller_lag_linear_tie_step": [int(np.sum(signs == x)) for x in (-1, 0, 1)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cityflow", type=Path, required=True, help="CityFlowV2 dataset root")
    parser.add_argument("--tracking", type=Path, required=True, help="Tracking root with split/scene/camera folders")
    parser.add_argument("--features", type=Path, required=True, help="Directory containing per-scene .npz files")
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="Directory with one timing.json per scene")
    parser.add_argument("--scenes", nargs="+", choices=["S01", "S02", "S03", "S04", "S05"],
                        default=["S01"], help="Default: S01, the scene reported in the paper")
    args = parser.parse_args()
    for scene in args.scenes:
        path = args.out / scene / "timing.json"
        if not path.is_file():
            parser.error(f"Missing {path}")
        timing = json.loads(path.read_text(encoding="utf-8"))
        obs, hits = observations(scene, args.cityflow, args.tracking, args.features)
        result = compare(scene, timing, obs, hits)
        destination = path.with_name("lag_interpolation.json")
        destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(destination)


if __name__ == "__main__":
    main()
