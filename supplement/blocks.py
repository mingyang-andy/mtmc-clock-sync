"""Post hoc paired block sensitivity for the two CityFlowV2 validation scenes.

Run from the study work directory containing private/{scene}_{arm}.json.
Each graph is constructed jointly across its arms, never across scenes.
Only aggregate diagnostics and contrasts are written to blocks.json.
"""
import json
from pathlib import Path

import numpy as np


SEED, N = 20261023, 1000
SCENES = ("S02", "S05")
ON = ("Base4", "Full4")
ALL = ON + ("Base0", "Full0")
N_GT = {"S02": 145, "S05": 337}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_arm(scene, arm):
    label = scene + "_" + arm
    obj = json.loads((Path("private") / (label + ".json")).read_text(encoding="utf-8"))
    units = {int(key): val for key, val in obj["units"].items()}
    ids = sorted(units)
    require(len(ids) == len(obj["units"]) == N_GT[scene], label + ": unexpected GT count")
    counts = np.asarray([units[i] for i in ids], dtype=np.float64)
    fixed_fp = float(obj["false_tracks"])
    require(counts.shape == (len(ids), 3), label + ": expected [TP, FN, FP] per GT")
    require(np.isfinite(counts).all() and (counts >= 0).all() and
            (counts == np.rint(counts)).all(), label + ": invalid counts")
    require(np.isfinite(fixed_fp) and fixed_fp >= 0 and fixed_fp.is_integer(),
            label + ": invalid fixed FP count")
    require((counts[:, :2].sum(axis=1) > 0).all(), label + ": empty GT identity")
    # Prediction IDs have meaning only within one scene and arm.
    neighbors = {}
    linked_gt = set()
    for oid, hid in obj["links"]:
        require(isinstance(oid, int) and oid in units and isinstance(hid, int),
                label + ": invalid overlap edge")
        neighbors.setdefault(hid, set()).add(oid)
        linked_gt.add(oid)
    require(all(oid in linked_gt for oid, row in zip(ids, counts) if row[0] > 0),
            label + ": TP without an overlap edge")
    return ids, counts, fixed_fp, neighbors


def components(ids, arms, data):
    """Project each prediction's positive-overlap neighbors to a star on GT IDs."""
    idx = {oid: i for i, oid in enumerate(ids)}
    parent = list(range(len(ids)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # The graph contains all GT identities, including those never matched.
    for arm in arms:
        for adjacent in data[arm][3].values():
            nodes = iter(adjacent)
            anchor = idx[next(nodes)]
            for oid in nodes:
                a, b = root(anchor), root(idx[oid])
                parent[max(a, b)] = min(a, b)
    grouped = {}
    for i in range(len(ids)):
        grouped.setdefault(root(i), []).append(i)
    # Order by the smallest GT ID, independent of JSON order and set iteration.
    groups = sorted(grouped.values(), key=lambda g: g[0])
    group = np.empty(len(ids), dtype=np.int64)
    for j, members in enumerate(groups):
        group[members] = j
    for arm in arms:
        for adjacent in data[arm][3].values():
            require(len({group[idx[i]] for i in adjacent}) == 1,
                    "A prediction connects two distinct blocks")
    return group, len(groups)


def score(counts, fixed_fp):
    """IDF1 in percent. Pure false-track FP are added once per arm and draw."""
    tp, fn, fp = np.moveaxis(counts, -1, 0)
    return 200.0 * tp / (2.0 * tp + fn + fp + fixed_fp)


def draw_scene(scene, arms, data):
    ids = data[arms[0]][0]
    group, k = components(ids, arms, data)
    sizes = np.bincount(group, minlength=k)
    gt_mass = data[arms[0]][1][:, :2].sum(axis=1)
    mass = np.bincount(group, weights=gt_mass, minlength=k)
    diagnostic = {
        "n_gt": len(ids), "n_blocks": k,
        "n_singletons": int((sizes == 1).sum()),
        "max_block": int(sizes.max()),
        "max_fraction": float(sizes.max() / len(ids)),
        "max_gt_detection_fraction": float(mass.max() / mass.sum()),
        "one_block_only": k == 1,
        "one_block_holds_majority_of_gt": bool(sizes.max() * 2 > len(ids)),
        "point_idf1_percent": {},
    }
    # Same scene-specific RNG convention as bootstrap_ci.paired_bootstrap.
    # Draw k whole components uniformly with replacement, not k identities.
    rng = np.random.default_rng([SEED, int(scene[1:])])
    pick = rng.integers(0, k, size=(N, k))
    values = {}
    for arm in arms:
        _, rows, fixed_fp, _ = data[arm]
        block_counts = np.zeros((k, 3), dtype=np.float64)
        np.add.at(block_counts, group, rows)
        require(np.array_equal(block_counts.sum(axis=0), rows.sum(axis=0)),
                scene + " " + arm + ": lost counts in block aggregation")
        point = float(score(rows.sum(axis=0), fixed_fp))
        diagnostic["point_idf1_percent"][arm] = point
        # Index 0 holds the original point. Subsequent rows are paired draws.
        values[arm] = np.r_[point, score(block_counts[pick].sum(axis=1), fixed_fp)]
    on = values["Full4"] - values["Base4"]
    differences = {"on": on}
    if "Full0" in values:
        off = values["Full0"] - values["Base0"]
        differences.update(off=off, interaction=on - off,
                           policy_base=values["Base4"] - values["Base0"],
                           policy_full=values["Full4"] - values["Full0"])
    return diagnostic, differences


def summarize(values):
    return {"point": float(values[0]),
            "ci95": np.percentile(values[1:], [2.5, 97.5]).tolist(),
            "se": float(np.std(values[1:], ddof=1))}


def analyze(arms, data):
    diagnostics, differences = {}, {}
    for scene in SCENES:
        diagnostics[scene], differences[scene] = draw_scene(scene, arms, data[scene])
    contrasts = {}
    for name in differences[SCENES[0]]:
        columns = [differences[s][name] for s in SCENES]
        contrasts[name] = {
            "per_scene": {s: summarize(col) for s, col in zip(SCENES, columns)},
            "pooled": summarize(np.mean(columns, axis=0)),
        }
    return {"arms": list(arms), "scenes": diagnostics, "contrasts": contrasts}


def main():
    data = {}
    for scene in SCENES:
        data[scene] = {a: read_arm(scene, a) for a in ALL}
        ids, rows, _, _ = data[scene][ON[0]]
        for arm in ALL:
            other_ids, other_rows, _, _ = data[scene][arm]
            require(ids == other_ids and np.array_equal(rows[:, :2].sum(axis=1),
                                                        other_rows[:, :2].sum(axis=1)),
                    scene + ": GT identities or per-identity detection totals differ across arms")
    out = {
        "seed": SEED, "resamples": N, "scenes": list(SCENES),
        "units": "Contrasts and percentile intervals in IDF1 percentage points.",
        "estimands": "on/off = Full minus Base with/without the four rules. "
                     "interaction = on minus off. policy_base and policy_full = enabled minus disabled. "
                     "pooled is the equal mean of the two scene differences in each replicate.",
        "design": "Post hoc. Connect GT identities through shared positive-overlap predictions "
                  "within each arm. Union these links over the indicated arms within each scene. "
                  "Include isolated GT as singletons. Draw as many connected components as observed, "
                  "uniformly with replacement, using the same draw across arms in each graph.",
        "diagnostics": "max_fraction is the largest share of GT identities in any one block. "
                       "max_gt_detection_fraction is the largest share of GT detections.",
        "limits": "Assignments, fragment allocation, overlap graph and pure false-track counts "
                  "remain fixed. No reassignment or new-site inference. Few or dominant blocks "
                  "make percentile intervals unstable. A single block gives no resampling information. "
                  "The two graphs use the same seed but can have different units. "
                  "Use only the four-arm graph for the paired interaction.",
        "on_only": analyze(ON, data),
        "all_four": analyze(ALL, data),
    }
    for scene in SCENES:
        first, second = [out[key]["scenes"][scene] for key in ("on_only", "all_four")]
        require(second["n_blocks"] <= first["n_blocks"] and
                second["max_block"] >= first["max_block"], "Invalid nested graphs")
    Path("blocks.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n",
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
