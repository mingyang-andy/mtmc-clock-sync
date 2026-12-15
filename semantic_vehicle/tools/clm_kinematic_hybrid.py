"""Combination of the transit prior with camera links."""
from __future__ import annotations

from . import clm_baseline as clm
from . import kinematic_transit as kt


def hybrid_similarity(s, kin, beta, gamma, compatible, conflict, eps, mode):
    """Kinematic update first, CLM update last (so a hard CLM conflict is exactly -10, as in the CLM)."""
    return clm.clm_similarity(kt.link_similarity(s, kin, beta, gamma), compatible, conflict, eps, mode)
