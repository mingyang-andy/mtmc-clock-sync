"""Injected constant shifts and midpoint steps."""
from __future__ import annotations

from collections import defaultdict
import numpy as np
from . import pseudo_positive_gate as pg

SCAN_RANGE = 20.0


def injection(camera, kind, magnitude, midpoint):
    """f(camera, seconds) -> seconds adding the error to one camera (step: from the midpoint on)."""
    def perturb(cam, t):
        if cam != camera:
            return t
        if kind == "constant":
            return t + magnitude
        return t + np.where(np.asarray(t) >= midpoint, magnitude, 0.0)
    return perturb


def error_at(kind, magnitude, midpoint, t):
    return magnitude if kind == "constant" else (magnitude if t >= midpoint else 0.0)


def pair_windows(info):
    """{(a, b): [window indices]} where the pair has an estimate (both orders)."""
    out = defaultdict(list)
    for i, w in enumerate(info["windows"]):
        for key in w:
            a, b = key.split("-")
            out[(a, b)].append(i)
            out[(b, a)].append(i)
    return out


def recovery_error(camera, clean, perturbed_curves, kind, magnitude, midpoint):
    """Median over clean windows with a (camera, partner) estimate of |r + e|, r the change of the relative
    correction; perturbed curves are interpolated at the clean centres (no curve = no correction)."""
    centres = np.asarray(clean["centres"], dtype=float)
    windows = pair_windows(clean)

    def value(curves, cam, t):
        if cam not in curves:
            return 0.0
        c, v = curves[cam]
        return float(np.interp(t, c, v))
    clean_curves = {c: (centres, np.asarray(v, dtype=float)) for c, v in clean["curves"].items()}
    errors = []
    for (a, b), idx in windows.items():
        if a != camera:
            continue
        for i in idx:
            t = centres[i]
            r = (value(perturbed_curves, a, t) - value(perturbed_curves, b, t)) - (value(clean_curves, a, t) - value(clean_curves, b, t))
            errors.append(abs(r + error_at(kind, magnitude, midpoint, t)))
    return float(np.median(errors)) if errors else None


def in_range(camera, clean, kind, magnitude, midpoint):
    """|clean relative correction - e| <= SCAN_RANGE for every (camera, partner) estimate window."""
    centres = np.asarray(clean["centres"], dtype=float)
    curves = clean["curves"]
    for (a, b), idx in pair_windows(clean).items():
        if a != camera or a not in curves or b not in curves:
            continue
        for i in idx:
            rel = curves[a][i] - curves[b][i]
            if abs(rel - error_at(kind, magnitude, midpoint, centres[i])) > SCAN_RANGE:
                return False
    return True


def midpoints(scene):
    """Midpoint (dataset seconds) of each camera's time span."""
    offsets = {l.split()[0]: float(l.split()[1]) for l in
               (pg.CITYFLOW / "cam_timestamp" / f"{scene}.txt").read_text().splitlines() if l.strip()}
    frames = {l.split()[0]: int(l.split()[1]) for l in
              (pg.CITYFLOW / "cam_framenum" / f"{scene}.txt").read_text().splitlines() if l.strip()}
    return {c: offsets.get(c, 0.0) + frames[c] / pg.FPS.get(c, 10.0) / 2 for c in frames}
