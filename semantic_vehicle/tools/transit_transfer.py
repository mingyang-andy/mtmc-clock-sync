"""Test for truncated tracklets at the recording boundaries."""
from __future__ import annotations

import numpy as np

EDGE_FRAMES = 3


def truncation(tracklets, framenum):
    """(start_cut, end_cut) booleans: starts within the first EDGE_FRAMES frames / ends within the last ones."""
    cams = [t.camera.split("/")[-1] for t in tracklets]
    start = np.array([t.start_frame <= EDGE_FRAMES for t in tracklets])
    end = np.array([t.end_frame > framenum[c] - EDGE_FRAMES for t, c in zip(tracklets, cams)])
    return start, end
