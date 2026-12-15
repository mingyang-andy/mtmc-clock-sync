"""Controlled one-factor changes to time correction and transit scoring."""
from __future__ import annotations

from . import kinematic_transit as kt

BETA, GAMMA, THRESHOLD = 0.2, 0.1, 0.5
CONSTANT_WINDOW = 10 ** 7                      # longer than any scene: one window, one offset per camera
VARIANTS = {
    "R": {},
    "A1_heading_only": {"terms": "heading"},
    "A2_time_only": {"terms": "time"},
    "B1_hard_conflict": {"conflict": "hard"},
    "C1_sigma0.5": {"sigma": 0.5},
    "C2_sigma1.0": {"sigma": 1.0},
    "C3_horizon30": {"horizon": 30.0},
    "C4_horizon90": {"horizon": 90.0},
    "D1_window20": {"window_steps": 200, "hop_steps": 100},
    "D2_window45": {"window_steps": 450, "hop_steps": 225},
    "D3_mean_gauge": {"gauge": "mean"},
    "D4_constant_offset": {"window_steps": CONSTANT_WINDOW},
}


def sync_params(variant):
    """Drift-estimation keyword arguments of a variant (registered defaults filled in)."""
    p = VARIANTS[variant]
    return {"window_steps": p.get("window_steps", kt.WINDOW_STEPS), "hop_steps": p.get("hop_steps", kt.HOP_STEPS),
            "gauge": p.get("gauge", "median")}
