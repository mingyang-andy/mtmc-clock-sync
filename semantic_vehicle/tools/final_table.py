"""Frozen comparison configurations. V4 denotes appearance only and before denotes Base."""
from __future__ import annotations

from . import clm_baseline as clm
from . import clm_kinematic_hybrid as hy
from . import geometry_linking as gl
from . import kinematic_transit as kt

ROWS = ("V4", "before", "CLM", "CLM_our_sync", "ours", "hybrid", "R_rule")
PRE = {}


def mapping_for(row, scene):
    s = gl.SCENES[scene]["s"]
    must_ds, _ = PRE[("inputs", scene, "dataset")]
    must_d, kin_d = PRE[("inputs", scene, "drift")]
    if row == "V4":
        return gl.constrained_mappings(scene, gl.BASELINE, [0.5])[0.5]
    if row == "before":
        return kt.mappings(scene, must_ds, s, [0.5])[0.5]
    if row == "ours":
        return kt.mappings(scene, must_d, kt.link_similarity(s, kin_d, 0.2, 0.1), [0.5])[0.5]
    if row == "R_rule":
        must_r, kin_r = PRE[("inputs", scene, "rule")]
        return kt.mappings(scene, must_r, kt.link_similarity(s, kin_r, 0.2, 0.1), [0.5])[0.5]
    if row == "CLM":
        _, comp, conf = PRE[("clm", scene, "dataset")]["by_k"][3]
        return kt.mappings(scene, must_ds, clm.clm_similarity(s, comp, conf, 0.1, "soft"), [0.5])[0.5]
    if row == "CLM_our_sync":
        _, comp, conf = PRE[("clm", scene, "drift")]["by_k"][2]
        return kt.mappings(scene, must_d, clm.clm_similarity(s, comp, conf, 0.3, "soft"), [0.5])[0.5]
    _, comp, conf = PRE[("clm", scene, "drift")]["by_k"][3]                     # hybrid
    return kt.mappings(scene, must_d, hy.hybrid_similarity(s, kin_d, 0.2, 0.1, comp, conf, 0.1, "soft"), [0.52])[0.52]
