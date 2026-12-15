"""Local metric trajectories and endpoint motion estimates."""
from __future__ import annotations

import math
import numpy as np
from . import pseudo_positive_gate as pg

WINDOW_S, MIN_POINTS, MIN_SPEED, MIN_DIST = 2.0, 5, 1.0, 2.0


def metric_tracks(ground):
    """{key: (t seconds, xy metres)} around the mean (lat, lon) of all points."""
    points = np.array([p for track in ground.values() for p in track.values()])
    lat0, lon0 = points.mean(axis=0)
    kx, ky = pg.METRES_PER_DEGREE * math.cos(math.radians(lat0)), pg.METRES_PER_DEGREE
    out = {}
    for key, track in ground.items():
        steps = sorted(track)
        latlon = np.array([track[s] for s in steps])
        out[key] = (np.array(steps) / 10.0, np.c_[(latlon[:, 1] - lon0) * kx, (latlon[:, 0] - lat0) * ky])
    return out


def state(t, xy, which):
    """(position, velocity) at the exit (last WINDOW_S) or entry (first WINDOW_S), or None."""
    if not len(t):
        return None
    sel = t >= t.max() - WINDOW_S if which == "exit" else t <= t.min() + WINDOW_S
    ts, pts = t[sel], xy[sel]
    if len(ts) < MIN_POINTS or np.ptp(ts) <= 0:
        return None
    velocity = np.array([np.polyfit(ts, pts[:, k], 1)[0] for k in (0, 1)])
    if np.linalg.norm(velocity) < MIN_SPEED:
        return None
    position = np.median(pts[-3:] if which == "exit" else pts[:3], axis=0)
    return position, velocity


def pair_physics(exit_state, entry_state, dt):
    """(cos_a, cos_b, r) for a exit state, b entry state and the observed gap dt."""
    (pa, va), (pb, vb) = exit_state, entry_state
    d = pb - pa
    dist = np.linalg.norm(d)
    if dist < MIN_DIST:
        cos_a = cos_b = 1.0
    else:
        cos_a = float(va @ d / (np.linalg.norm(va) * dist))
        cos_b = float(vb @ d / (np.linalg.norm(vb) * dist))
    speed = 0.5 * (np.linalg.norm(va) + np.linalg.norm(vb))
    return cos_a, cos_b, float(dt / (max(dist, MIN_DIST) / speed))
