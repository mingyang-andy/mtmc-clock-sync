"""Camera-link endpoint descriptors."""
from __future__ import annotations

import numpy as np
from . import output_policy as op

DIR_WEIGHT, DIR_STEPS, MAX_K, MIN_PER_COMPONENT = 0.5, 10, 8, 5


def descriptors(tracklets, sizes):
    """(exit, entry) feature arrays [n, 4]: normalised bottom-centre and DIR_WEIGHT x unit direction."""
    out = []
    for which in ("exit", "entry"):
        rows = []
        for t in tracklets:
            w, h = sizes[t.camera]
            obs = sorted(t.observations, key=lambda o: o.frame)
            seq = obs[-DIR_STEPS:] if which == "exit" else obs[:DIR_STEPS]
            pts = np.array([[(o.tlbr[0] + o.tlbr[2]) / 2, o.tlbr[3]] for o in seq], dtype=float)
            end = pts[-1] if which == "exit" else pts[0]
            move = pts[-1] - pts[0]
            norm = np.linalg.norm(move)
            direction = move / norm if norm > 1e-6 else np.zeros(2)
            rows.append([end[0] / w, end[1] / h, DIR_WEIGHT * direction[0], DIR_WEIGHT * direction[1]])
        out.append(np.asarray(rows))
    return out[0], out[1]


def image_sizes(scene, tracklets):
    from PIL import Image
    sizes = {}
    for t in tracklets:
        if t.camera not in sizes:
            with Image.open(op.CITYFLOW / t.camera / "roi.jpg") as image:
                sizes[t.camera] = image.size
    return sizes
