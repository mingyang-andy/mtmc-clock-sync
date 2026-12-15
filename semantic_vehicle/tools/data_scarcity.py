"""Frame bounds for tracks re-extracted on short recordings."""
import math
from . import output_policy as op
from . import pseudo_positive_gate as pg


def max_frames(cut, offset, fps, frames):
    """Last kept frame of a camera: frames f with (f - 1) / fps + offset <= cut, clipped to [0, frames]."""
    if cut < offset:
        return 0
    return int(min(frames, math.floor((cut - offset) * fps + 1e-9) + 1))


def scene_cut(scene, cut):
    """{camera name: last kept frame} for one dev scene."""
    offsets = {l.split()[0]: float(l.split()[1]) for l in
               (op.CITYFLOW / "cam_timestamp" / f"{scene}.txt").read_text().splitlines() if l.strip()}
    counts = {l.split()[0]: int(l.split()[1]) for l in
              (op.CITYFLOW / "cam_framenum" / f"{scene}.txt").read_text().splitlines() if l.strip()}
    return {c: max_frames(cut, offsets.get(c, 0.0), pg.FPS.get(c, 10.0), n) for c, n in counts.items()}
