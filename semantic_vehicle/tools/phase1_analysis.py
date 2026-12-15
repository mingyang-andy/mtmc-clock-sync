"""Leave-one-scene-out threshold transfer."""
from __future__ import annotations

import numpy as np

DEV = ("S01", "S03", "S04")


def loso(curves, scenes=DEV):
    """{held-out scene: {...}} for a family {config: {scene: {threshold: idf1}}}: select on the other scenes,
    evaluate on the held-out one; regret = held-out best over the family - held-out value."""
    out = {}
    for held in scenes:
        train = [s for s in scenes if s != held]
        best = None
        for config, per in curves.items():
            for t in per[held]:
                value = float(np.mean([per[s][t] for s in train]))
                if best is None or value > best[0]:
                    best = (value, config, t)
        _, config, t = best
        held_value = curves[config][held][t]
        held_best = max(v for per in curves.values() for v in per[held].values())
        out[held] = {"config": config, "threshold": t, "idf1": held_value, "own_best": held_best,
                     "regret": held_best - held_value}
    return out


def plateau(curve, tolerance=0.01):
    """Thresholds whose dev-mean IDF1 is within ``tolerance`` of the best (curve: {threshold: value})."""
    best = max(curve.values())
    keys = sorted((float(t) for t, v in curve.items() if v >= best - tolerance))
    return [min(keys), max(keys)] if keys else None
