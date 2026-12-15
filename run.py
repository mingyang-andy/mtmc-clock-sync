"""Offline CityFlowV2 association from local MOT tracklets and cached descriptors."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from semantic_vehicle.tools import association_module as am
from semantic_vehicle.tools import association_variants as av
from semantic_vehicle.tools import bootstrap_ci as bc
from semantic_vehicle.tools import clm_baseline as clm
from semantic_vehicle.tools import calibration_noise as cn
from semantic_vehicle.tools import camera_dropout as cd
from semantic_vehicle.tools import clock_perturbation as cp
from semantic_vehicle.tools import data_scarcity as ds
from semantic_vehicle.tools import final_table as ft
from semantic_vehicle.tools import geometry_linking as gl
from semantic_vehicle.tools import kinematic_ablations as ka
from semantic_vehicle.tools import kinematic_transit as kt
from semantic_vehicle.tools import oracle_topology as ot
from semantic_vehicle.tools import output_policy as op
from semantic_vehicle.tools import pseudo_positive_gate as pg
from semantic_vehicle.tools.label_matching import lenient_truth

ROOT = Path(__file__).resolve().parent
NAMES = {"appearance": "V4", "base": "before", "clm": "CLM", "clm-sync": "CLM_our_sync",
         "ours": "ours", "hybrid": "hybrid", "verified": "R_rule"}
EXTRA = ("heading", "time", "sync", "prior", "prior-tuned", "oracle")
SYNC = {"ours", "hybrid", "verified", "clm-sync", "heading", "time", "sync", "oracle"}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def configure_test(args, scene):
    """Apply an optional development perturbation before reading tracks."""
    if args.refit_px is not None:
        def hook(name, camera, calibration):
            seed = cn.camera_seed(camera, args.refit_px, args.draw)
            return cn.refit(calibration, cn.image_size(name, camera), args.refit_px, np.random.default_rng(seed))
        pg.CALIBRATION_HOOK = hook
    elif args.inject:
        cam, kind, shift = args.inject
        midpoints = cp.midpoints(scene)
        if cam not in midpoints or kind not in ("constant", "step"):
            raise ValueError("Expected a camera in this scene and 'constant' or 'step'")
        pg.PERTURB[scene] = cp.injection(cam, kind, float(shift), midpoints[cam])
    elif args.drop:
        # Replay the original single RNG stream in its fixed scene and level order.
        rng = np.random.default_rng(cd.SEED)
        subsets = []
        for name, levels in cd.LEVELS.items():
            cams = sorted(op.framenum(name))
            for k in levels:
                draws = cd.draw_subsets(cams, k, cd.N_SUBSETS, rng)
                if name == scene:
                    subsets.extend(draws)
            if name == scene:
                break
        removed = subsets[args.drop - 1]
        counts = op.framenum(scene)
        op.FRAME_CUT[scene] = {int(c[1:]): 0 if c in removed else n for c, n in counts.items()}
        print(f"{scene}  omitted cameras {removed}", flush=True)
    elif args.duration:
        op.FRAME_CUT[scene] = {int(c[1:]): n for c, n in ds.scene_cut(scene, args.duration).items()}


def load_tracks(scene, tracking, features):
    split = kt.split_of(scene)
    ts = []
    for folder in sorted((op.CITYFLOW / split / scene).glob("c[0-9][0-9][0-9]")):
        limit = op.FRAME_CUT.get(scene, {}).get(int(folder.name[1:]))
        if limit == 0:
            continue
        camera = f"{split}/{scene}/{folder.name}"
        mot = tracking / camera / op.METHOD / "results.txt"
        frames = am.load_mot_results(mot)
        if limit and frames and max(frames) > limit:
            raise ValueError(f"{mot} exceeds the requested cut. Re-track the truncated video first.")
        ts.extend(am.build_tracklets(camera, frames))
    keys = [f"{t.camera}|{t.local_track_id}" for t in ts]
    if not keys:
        raise ValueError(f"No tracks found for {scene}")
    features_list = []
    with np.load(features / f"{scene}.npz", allow_pickle=False) as cache:
        missing = set(keys).difference(cache.files)
        extra = set(cache.files).difference(keys)
        skipped = {f"c{c:03d}" for c, n in op.FRAME_CUT.get(scene, {}).items() if not n}
        if missing or cd.keep_nodes(dict.fromkeys(extra), skipped):
            raise ValueError(f"{scene}: expected exactly {len(keys)} feature keys, {len(missing)} missing")
        for key in keys:
            nodes = am._feature_nodes(cache[key])
            if not len(nodes) or not np.isfinite(nodes).all():
                raise ValueError(f"Invalid descriptor for {key}")
            # Frozen preprocessing used by the original tracklet feature loader.
            aligned = np.stack([(x / (np.linalg.norm(x) + 1e-6)).astype(np.float32) for x in nodes])
            features_list.append(am._feature_mean(aligned))
    cams = np.asarray([t.camera for t in ts])
    bits = {c: 1 << k for k, c in enumerate(sorted(set(cams)))}
    e = av.embeddings_for("V4", features_list, cams)
    gl.SCENES[scene] = {"tracklets": ts, "keys": keys, "e": e, "s": av.similarity("V4", e, cams),
                        "cam_bits": [bits[c] for c in cams], "kwargs": {}, "must": {}, "neg": {}}
    return ts, keys


def oracle_map(scene, must, info):
    keys = gl.SCENES[scene]["keys"]
    gt = ot.gt_transits(info["transits"], keys, lenient_truth(op.SCENE_DATA[scene]))
    args = ("camera", info["cams"], info["exit_zone"], info["entry_zone"])
    links = ot.oracle_links(gt, *args)
    kdes = {k: clm.fit_kde(gaps) for k, gaps in links.items()}
    good, bad = ot.classify(info["transits"], kdes, *args)
    s = clm.clm_similarity(gl.SCENES[scene]["s"], good, bad, 0.3, "soft")
    return kt.mappings(scene, must, s, [0.46])[0.46]


def mappings(scene, methods, ablate, directory):
    tracks, keys = gl.SCENES[scene]["tracklets"], gl.SCENES[scene]["keys"]
    pre = ft.PRE
    s = gl.SCENES[scene]["s"]
    nominal = ("inputs", scene, "dataset")
    drift = ("inputs", scene, "drift")
    pre[nominal] = kt.scene_inputs(scene, "dataset")
    pre[drift] = ([], {})
    if SYNC.intersection(methods) or ablate:
        print(f"{scene}  estimating time offsets", flush=True)
        info, curves = kt.estimate_drift(scene, tracks, keys)
        dump(directory / "timing.json", info)
        dump(directory / "verification.json", kt.verified_cameras(info))
        kt.PRE[scene, "curves"] = clm.PRE[scene, "curves"] = curves
        pre[drift] = kt.scene_inputs(scene, "drift")
        if "verified" in methods:
            pre["inputs", scene, "rule"] = kt.scene_inputs(scene, "drift", curves=kt.rule_curves(info, curves))
    if "clm" in methods:
        pre["clm", scene, "dataset"] = clm.scene_clm(scene, "dataset")
    if {"hybrid", "clm-sync", "oracle"}.intersection(methods):
        pre["clm", scene, "drift"] = clm.scene_clm(scene, "drift")
    for method in methods:
        if method in NAMES:
            yield method, ft.mapping_for(NAMES[method], scene)
        elif method == "oracle":
            yield method, oracle_map(scene, pre[drift][0], pre["clm", scene, "drift"])
        else:
            if method in ("heading", "time"):
                must, kin = kt.scene_inputs(scene, "drift", terms=method)
            else:
                must, kin = pre[drift] if method == "sync" else pre[nominal]
            beta, threshold = (0.3, 0.58) if method == "prior-tuned" else (0.2, 0.50)
            score = s if method == "sync" else kt.link_similarity(s, kin, beta, 0.1)
            yield method, kt.mappings(scene, must, score, [threshold])[threshold]
    if ablate:
        for name, variant in ka.VARIANTS.items():
            if name == "R":
                continue
            params = ka.sync_params(name)
            alt = curves if params == ka.sync_params("R") else kt.estimate_drift(scene, tracks, keys, **params)[1]
            options = {k: v for k, v in variant.items() if k in ("terms", "sigma", "horizon")}
            must, kin = kt.scene_inputs(scene, "drift", curves=alt, **options)
            score = kt.link_similarity(s, kin, 0.2, 0.1, variant.get("conflict", "soft"))
            yield name, kt.mappings(scene, must, score, [0.5])[0.5]
        for name, pair, b, g in [("B2_bonus_only", drift, 0.2, 0.0), ("B3_penalty_only", drift, 0.0, 0.1),
                                  ("D5_no_sync", nominal, 0.2, 0.1)]:
            must, kin = pre[pair]
            yield name, kt.mappings(scene, must, kt.link_similarity(s, kin, b, g), [0.5])[0.5]


def write_predictions(path, data, mapping, policy):
    data = op.with_mapping(data, mapping)
    mask, boxes = op.policy_mask(data, "stack", policy)
    boxes = np.rint(boxes[mask]).astype(np.int64)
    rows = np.c_[data["cam"][mask], data["gid"][mask], data["frame"][mask], boxes,
                 -np.ones((len(boxes), 2), dtype=np.int64)]
    np.savetxt(path, rows[(boxes[:, 2] > 0) & (boxes[:, 3] > 0)], fmt="%d")


def confidence_intervals(tables, scores, scenes, methods):
    samples = bc.paired_bootstrap(tables, scenes, methods, bc.N_RESAMPLES, bc.SEED)
    result = {}
    for other in methods:
        if other == "ours":
            continue
        delta = 100 * (samples["ours"] - samples[other])
        point = np.array([scores[s]["ours"]["idf1"] - scores[s][other]["idf1"] for s in scenes])
        per_scene = {s: {"delta_pp": float(point[j]), **bc.interval(delta[:, j])} for j, s in enumerate(scenes)}
        result[f"ours - {other}"] = {**per_scene, "mean": {"delta_pp": float(point.mean()),
                                                          **bc.interval(delta.mean(axis=1))}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cityflow", type=Path, default=Path("dataset/CityFlow"))
    parser.add_argument("--tracking", type=Path, default=Path("tracks"))
    parser.add_argument("--features", type=Path, default=Path("features"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--policy", type=Path, default=ROOT / "configs/output_policy.json")
    parser.add_argument("--scenes", nargs="+", choices=kt.DEV + kt.TEST, required=True)
    parser.add_argument("--methods", nargs="+", choices=tuple(NAMES) + EXTRA, default=["base", "ours"])
    parser.add_argument("--evaluate", action="store_true", help="Run the separately supplied AIC22 evaluator.")
    parser.add_argument("--bootstrap", action="store_true", help="Paired intervals for Ours minus each comparator.")
    parser.add_argument("--ablations", action="store_true", help="Add the 14 one-factor changes on development scenes.")
    tests = parser.add_mutually_exclusive_group()
    tests.add_argument("--refit-px", choices=cn.SIGMAS, type=float, help="Refit even at zero added noise.")
    tests.add_argument("--inject", nargs=3, metavar=("CAMERA", "KIND", "SECONDS"), help="constant or step")
    tests.add_argument("--duration", type=int, choices=[60, 120], help="Use pre-truncated tracks and descriptors.")
    tests.add_argument("--drop", type=int, choices=range(1, 11), help="Seeded dropout subset index, S01 or S04.")
    parser.add_argument("--draw", type=int, choices=range(3), default=0, help="Noise draw index, starting at zero.")
    args = parser.parse_args()
    if any(x is not None for x in (args.drop, args.inject, args.refit_px, args.duration)):
        if not set(args.scenes).issubset(kt.DEV) or args.ablations:
            parser.error("Perturbations require development scenes without --ablations")
    if args.drop or args.inject:
        if len(args.scenes) != 1 or args.scenes[0] not in cd.LEVELS:
            parser.error("Specify a single scene, S01 or S04, for camera dropout or clock injection")
    if (args.bootstrap or "oracle" in args.methods) and not args.evaluate:
        parser.error("--bootstrap and oracle require --evaluate")
    if args.bootstrap and ("ours" not in args.methods or len(set(args.methods)) < 2):
        parser.error("--bootstrap requires ours and at least one comparator")
    if args.ablations and (not set(args.scenes).issubset(kt.DEV) or "ours" not in args.methods):
        parser.error("--ablations requires ours and development scenes only")
    if len(set(args.scenes)) != len(args.scenes) or len(set(args.methods)) != len(args.methods):
        parser.error("Duplicated scene or method")
    policy = json.loads(args.policy.read_text(encoding="utf8"))
    pg.CITYFLOW = op.CITYFLOW = args.cityflow.resolve()
    op.EVALUATOR = op.CITYFLOW / "eval/eval.py"
    scores, tables = {}, {}
    for scene in args.scenes:
        directory = args.out / scene
        directory.mkdir(parents=True, exist_ok=True)
        configure_test(args, scene)
        tracks, _ = load_tracks(scene, args.tracking, args.features)
        print(f"{scene}  {len(tracks)} tracklets", flush=True)
        namespace = op.official() if args.evaluate else None
        data = op.SCENE_DATA[scene] = op.load_scene(scene, namespace, args.tracking, args.out)
        scores[scene], tables[scene] = {}, {}
        for method, mapping in mappings(scene, args.methods, args.ablations, directory):
            write_predictions(directory / f"{method}.txt", data, mapping, policy)
            if not args.evaluate:
                continue
            if args.bootstrap and method in args.methods:
                raw, units, fp = bc.decomposed(scene, mapping, policy)
                tables[scene][method] = units, fp
                tp = raw["idtp"]
                metrics = {"idf1": raw["idf1"], "idp": tp / max(1, tp + raw["idfp"]),
                           "idr": tp / max(1, tp + raw["idfn"])}
            else:
                current = op.with_mapping(data, mapping)
                metrics = op.evaluate(current, *op.policy_mask(current, "stack", policy))
            scores[scene][method] = {k: None if v is None else 100 * v for k, v in metrics.items()}
            print(f'{scene}  {method}  IDF1 {scores[scene][method]["idf1"]:.4f}', flush=True)
            dump(directory / "metrics.json", scores[scene])
        for cache in (ft.PRE, kt.PRE, clm.PRE, gl.SCENES, op.SCENE_DATA):
            cache.clear()
    if args.bootstrap:
        dump(args.out / "paired.json", confidence_intervals(tables, scores, args.scenes, args.methods))


if __name__ == "__main__":
    main()
