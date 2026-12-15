"""Ground projection, clock corrections and mutual geometric matching."""
from __future__ import annotations

import itertools
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CITYFLOW = ROOT / "dataset/CityFlow"
GEO_MIN_COMMON = 5
METRES_PER_DEGREE = 111_320.0
FPS = {"c015": 8.0}            # ReadMe: all videos are 10 FPS except c015
OFFSET_OVERRIDE = {}           # {scene: {camera: seconds added to cam_timestamp}}; empty = dataset offsets
TIME_FUNC = {}                 # {scene: f(camera, seconds array) -> corrected seconds}; time-varying sync
PERTURB = {}                   # {scene: f(camera, seconds array) -> seconds}: injected clock errors, before any sync
CALIBRATION_HOOK = None        # f(scene, camera, (H, K, D)) -> (H', K, D): perturbed calibration (noise experiment)


def read_calibration(path):
    """(H, K, D): GPS->image homography plus, where the file has them, intrinsics and distortion of the undistorted
    image the homography refers to (S01/c005 and S04/c035 among the dev cameras)."""
    rows = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            name, values = line.split(":", 1)
            rows[name.strip().lower()] = [[float(v) for v in row.split()] for row in values.split(";")]
    h = np.array(rows["homography matrix"])
    if "intrinsic parameter matrix" in rows:
        return h, np.array(rows["intrinsic parameter matrix"]), np.array(rows["distortion coefficients"][0])
    return h, None, None


def to_ground(points, calibration):
    """Image pixels (N, 2) -> (lat, lon) through the inverse homography, undistorting first when needed."""
    h, k, dist = calibration
    if k is not None:
        import cv2  # type: ignore
        points = cv2.undistortPoints(points.reshape(-1, 1, 2).astype(np.float64), k, dist, P=k).reshape(-1, 2)
    gps = np.c_[points, np.ones(len(points))] @ np.linalg.inv(h).T
    return gps[:, :2] / gps[:, 2:3]


def ground_tracks(tracklets, split, scene):
    """{key: {global 0.1 s step: (lat, lon)}} of the box bottom-centres, synchronised with cam_timestamp offsets."""
    offsets = {line.split()[0]: float(line.split()[1])
               for line in (CITYFLOW / "cam_timestamp" / f"{scene}.txt").read_text().splitlines() if line.strip()}
    for cam, delta in OFFSET_OVERRIDE.get(scene, {}).items():
        offsets[cam] += delta
    calibrations = {}
    out = {}
    for t in tracklets:
        cam = t.camera.split("/")[-1]
        if cam not in calibrations:
            calibrations[cam] = read_calibration(CITYFLOW / split / scene / cam / "calibration.txt")
            if CALIBRATION_HOOK is not None:
                calibrations[cam] = CALIBRATION_HOOK(scene, cam, calibrations[cam])
        points = np.array([[(o.tlbr[0] + o.tlbr[2]) / 2, o.tlbr[3]] for o in t.observations])
        gps = to_ground(points, calibrations[cam])
        fps = FPS.get(cam, 10.0)
        if scene in TIME_FUNC or scene in PERTURB:
            frames = np.array([o.frame for o in t.observations], dtype=float)
            order = np.argsort(frames, kind="stable")
            times = np.empty(len(frames))
            raw = (frames[order] - 1) / fps + offsets[cam]
            if scene in PERTURB:
                raw = PERTURB[scene](cam, raw)
            corrected = TIME_FUNC[scene](cam, raw) if scene in TIME_FUNC else raw
            times[order] = np.maximum.accumulate(corrected)            # time never runs backwards in a track
            steps = [int(v) for v in np.rint(10 * times)]
        else:
            steps = [int(round(10 * ((o.frame - 1) / fps + offsets[cam]))) for o in t.observations]
        out[f"{t.camera}|{t.local_track_id}"] = dict(zip(steps, map(tuple, gps)))
    return out


def geo_distances(ground, cameras):
    """Median ground distance (m) for cross-camera tracklet pairs with >= GEO_MIN_COMMON common steps."""
    keys = sorted(ground)
    spans = {k: (min(ground[k]), max(ground[k])) for k in keys}
    out = {}
    for a, b in itertools.combinations(keys, 2):
        if cameras[a] == cameras[b] or spans[a][1] < spans[b][0] or spans[b][1] < spans[a][0]:
            continue
        common = ground[a].keys() & ground[b].keys()
        if len(common) < GEO_MIN_COMMON:
            continue
        pa = np.array([ground[a][s] for s in common])
        pb = np.array([ground[b][s] for s in common])
        lat0 = math.radians(float(pa[:, 0].mean()))
        d = np.hypot((pa[:, 0] - pb[:, 0]) * METRES_PER_DEGREE, (pa[:, 1] - pb[:, 1]) * METRES_PER_DEGREE * math.cos(lat0))
        out[(a, b)] = float(np.median(d))
    return out


def geo_pairs(distances, cameras, d_max):
    """Pairs within d_max metres that are mutually nearest within their camera pair."""
    best = {}
    for (a, b), d in distances.items():
        if d > d_max:
            continue
        for x, y in ((a, b), (b, a)):
            slot = (x, cameras[y])
            if slot not in best or d < best[slot][1]:
                best[slot] = (y, d)
    return {tuple(sorted((a, b))) for (a, b), d in distances.items() if d <= d_max
            and best.get((a, cameras[b]), (None,))[0] == b and best.get((b, cameras[a]), (None,))[0] == a}
