# Reproducing the supplementary analyses

The Synthehicle timing experiment uses publicly downloadable text files. The CityFlowV2 analyses require the original study caches. The supplied JSON summaries can be inspected without either dataset.

Run python verify_summary.py in the extracted directory to verify coverage, mean errors, metric counts and contrasts using only the Python standard library. Run python verify_timing.py to recompute timing errors and camera verification decisions using the saved curves and pair estimates. Neither check reruns the offset search or the bootstrap.

For the tables, see the [results index](../results/README.md). For S06, see [file checks and historical submissions](S06.md).

## Setup

From the repository root, change to the supplement directory first.

~~~bash
cd supplement
~~~

The following steps use a separate checkout of the exact algorithm revision. Keep downloaded labels, tracking data, individual predictions and intermediate identity matches out of version control.

Run these commands in Bash from the unpacked supplement root using Git and Python 3.10. Work in a fresh copy. Reruns replace the manifest and result files.

```bash
set -eu
python3.10 -m venv .venv
. .venv/bin/activate
git clone https://github.com/mingyang-andy/mtmc-clock-sync.git code
git -C code checkout --detach 9c7524c980f65a82d0676d9294816f49ffe4f06f
python -m pip install -r code/requirements.txt requests
```

## Synthehicle timing experiment

We use the overlapping daytime training sequences from [Synthehicle by Fabian Herzog et al.](https://doi.org/10.1109/WACVW58289.2023.00005) ([dataset snapshot](https://huggingface.co/datasets/fubel/synthehicle/tree/e686f5854a10b139b3127b4206199f32b69bb673), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)). The downloader retrieves annotations, camera matrices and sequence metadata for 25 cameras. The supplement includes file hashes in `synthetic_inputs/manifest.json` and omits the labels. No images, simulator or model weights are required.

```bash
cp synthetic_inputs/manifest.json manifest.expected.json
cp synthetic_summary.json synthetic_summary.expected.json
python synthetic_inputs/fetch_inputs.py
python - <<'PY'
import json
from pathlib import Path
def hashes(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["complete"] and len(data["files"]) == 75
    return {f["path"]: f["sha256"] for f in data["files"]}
assert hashes("manifest.expected.json") == hashes("synthetic_inputs/manifest.json")
PY
for town in Town01 Town02 Town03 Town04 Town05; do
  for mode in nominal constant step; do
    python synthetic.py "$town" "$mode"
  done
done
python synthetic.py
```

The 15 runs write to `timing/`. Compare `synthetic_summary.json` with the saved copy. The fields `raw_mae_s` and `mae_s` give mean absolute relative timing error in seconds before and after correction. The town average weights eligible towns equally. See `synthetic_protocol.txt` for the fixed camera pairs, sample times and injected shifts. Annotated boxes form local trajectories within each camera. The experiment assesses clock recovery only and provides no cross-camera identity scores.

## CityFlowV2 sensitivity analyses

These post hoc checks use S02 and S05. Exact replay requires the authorized [CityFlowV2](https://www.aicitychallenge.org/) validation data, official evaluator and original private tracks, descriptors and clock estimates. These inputs are excluded. Set the environment variable `P` to their common root. The scripts expect the following paths relative to `P` for each scene, with lowercase scene names only in the run directory suffix.

```text
dataset/CityFlow/{cam_timestamp,cam_framenum,validation}/
dataset/CityFlow/eval/{eval.py,ground_truth_validation.txt}
yolo+sort/runs/cityflow_validation_<s02|s05>/validation/<scene>/<camera>/yolo_bytetrack/results.txt
runs/clip_fusion_20261017/features_frozen/clipreid_veri/<scene>.npz
runs/kinematic_transit_20261020/summary.json
```

Use the same environment and working directory as above. Keep the per-identity intermediates in `private/` confidential.

```bash
set -eu
test -d "$P/dataset/CityFlow"
umask 077
for scene in S02 S05; do
  for method in Base Full Heading Nearest; do
    python maps.py "$scene" "$method"
  done
  for arm in Base0 Base1 Base2 Base3 Base4 Full0 Full1 Full2 Full3 Full4 Heading4 Nearest4; do
    python assess.py "$scene" "$arm"
  done
done
python sensitivity.py
python blocks.py
```

`Full` denotes Ours. The digit counts cumulative output rules. Official evaluator filters remain active at stage 0. `Heading` sets the travel-time factor to one. `Nearest` uses the closest window center. `assess.py` checks Base and Full at stages 0 and 4 against `reference.json`. See the [analysis plan](analysis_plan.txt) for the contrasts. Both the identity resampling in `sensitivity.json` and the connected-group resampling in `blocks.json` hold assignments fixed. The intervals describe these recordings and cannot quantify transfer to unseen sites.

For Table 7B we report Ours minus each variant. In the JSON file, Heading-Full and Nearest-Full store the opposite direction. Negate the difference and reverse and negate the interval limits. Table 8B uses the stored gap0 through gap4 in order. The on-only graph in blocks.json describes the primary comparison. The graph over all four outputs is used for the change in that contrast when the policy is enabled.

The reference runs used Python 3.10.22, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.6.0 and motmetrics 1.4.0. The two interpolation rules use identical stored center values. In particular, the nearest-center rule does not refit the window solver.
