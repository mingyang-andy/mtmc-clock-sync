"""Ground-truth topology reference for labeled evaluation scenes only."""
from __future__ import annotations

from collections import defaultdict
from . import clm_baseline as clm

MIN_TRANSITS = 2
MIN_DENOMINATOR = 0.005          # oracle - before below 0.5 IDF1: share not meaningful


def gt_transits(transits, keys, truth):
    """Transit candidates whose two tracklets share a GT identity."""
    return {(a, b): gap for (a, b), gap in transits.items()
            if keys[a] in truth and keys[b] in truth and truth[keys[a]] == truth[keys[b]]}


def link_key(a, b, variant, cams, exit_zone, entry_zone):
    if variant == "camera":
        return (cams[a], cams[b])
    if exit_zone[a] is None or entry_zone[b] is None:
        return None
    return (exit_zone[a], entry_zone[b])


def oracle_links(gt, variant, cams, exit_zone, entry_zone):
    """{link key: GT gaps} for keys with >= MIN_TRANSITS GT transits."""
    groups = defaultdict(list)
    for (a, b), gap in gt.items():
        key = link_key(a, b, variant, cams, exit_zone, entry_zone)
        if key is not None:
            groups[key].append(gap)
    return {k: v for k, v in groups.items() if len(v) >= MIN_TRANSITS}


def classify(transits, kdes, variant, cams, exit_zone, entry_zone):
    """{(a, b): weight} compatible and the set of conflicting transit candidates, as clm.classify_transits."""
    compatible, conflict = {}, set()
    for (a, b), gap in transits.items():
        key = link_key(a, b, variant, cams, exit_zone, entry_zone)
        if key in kdes:
            kde, peak = kdes[key]
            density = float(kde(gap)[0])
            if density >= clm.KDE_RHO:
                compatible[(a, b)] = density / peak
                continue
        conflict.add((a, b))
    return compatible, conflict


def recovered_share(before, ours, oracle):
    """(ours - before) / (oracle - before), None when the oracle gain is below MIN_DENOMINATOR."""
    gain = oracle - before
    return None if gain < MIN_DENOMINATOR else (ours - before) / gain
