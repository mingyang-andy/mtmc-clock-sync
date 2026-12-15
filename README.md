# Clock self-synchronization and heading cues for vehicle association across calibrated cameras

This repository contains the offline association and evaluation code used in the study. It starts with per-camera vehicle tracklets, appearance descriptors, nominal frame times and camera calibrations registered to a common ground plane. It estimates time corrections from motion in overlapping views and scores transitions between cameras using heading and an optional travel-time factor.

**Start here:** [synthetic tests](tests) · [frozen configurations](semantic_vehicle/tools/final_table.py) · [aggregate results](results/README.md) · [optional feature extraction](frontend/README.md)

## Run without CityFlow

Use Python 3.10 in a virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --help
```

The tests build fictional tracks, calibration and appearance features in a temporary directory. The end-to-end example checks the sign of a three-second camera offset, associates six tracklets into three identities and verifies that two cameras cannot form a triangle. No benchmark files, model weights, GPU or internet connection are needed once the dependencies are installed.

## Prepare inputs for a real scene

Obtain CityFlowV2 (2022 Track 1) from the [AI City Challenge organizers](https://www.aicitychallenge.org/) under their terms. Keep the original camera directory names, timestamps, frame counts, ROI masks and calibration files. The official evaluator and labels are needed only for evaluation and label-based diagnostics. The repository excludes video, annotations, camera calibration files, model weights, tracklet caches and per-vehicle predictions.

The paper used COCO-pretrained YOLOv8m with ROI filtering, a confidence threshold of 0.30 and a minimum box area of 1,000 square pixels, followed by ByteTrack within each camera. **Supply the per-camera tracking results separately.** Detection and within-camera tracking are outside this release. The optional [CLIP-ReID extraction script](frontend/README.md) builds the appearance archives from the videos and these tracks. Changing the detector, tracker or embeddings can change the reported scores.

Example layout for S02, with one tracking file per camera:

```text
dataset/CityFlow/
  cam_timestamp/S02.txt
  cam_framenum/S02.txt
  validation/S02/c006/calibration.txt
  validation/S02/c006/roi.jpg
  eval/eval.py
  eval/ground_truth_validation.txt
tracks/validation/S02/c006/yolo_bytetrack/results.txt
features/S02.npz
```

- Use one comma-separated row per box with no header. The first seven fields are the 1-based frame, local track ID, left, top, width, height and confidence. Box coordinates are in pixels.
- Each NumPy archive contains one numeric array per tracklet, keyed by `split/scene/camera|local_id`, for example `validation/S02/c006|17`. Provide a D-vector or an N × D matrix of crop descriptors. The main experiments used up to eight 1,280-dimensional VeRi CLIP-ReID descriptors.
- S01, S03 and S04 use `train`. S02 and S05 use `validation`. S06 is outside this comparison. The paper assumes manual multi-camera registration and supplied ROI masks. The ground projection uses the inverse of the CityFlow ground-to-image homography.
- Override the default input directories with `--cityflow`, `--tracking` and `--features`. Choose a separate `--out` directory for each experiment. Running again in the same directory replaces outputs with the same names.

## Association and evaluation

```sh
# Inference from local tracklets, with no identity labels
python run.py --scenes S02 --methods base ours --out outputs

# Table 4, including the label-dependent oracle and paired intervals
python run.py --scenes S02 S05 --methods appearance base clm clm-sync hybrid verified ours oracle --evaluate --bootstrap --out outputs/main

# Fixed and separately tuned components in Table 3
python run.py --scenes S01 S03 S04 S02 S05 --methods base sync prior ours prior-tuned --evaluate --out outputs/components

# Table 7, the full model plus 14 one-factor development variants
python run.py --scenes S01 S03 S04 --methods ours --ablations --evaluate --out outputs/ablations
```

Under `--out`, each scene receives one prediction file per method in the nine-column CityFlow format, with camera ID, global ID, frame, box coordinates and two unused world coordinates. Runs with synchronization write `timing.json` and `verification.json`. With `--evaluate`, the adapter loads the official Python evaluator from your local dataset and writes `metrics.json` in percent. Only use a trusted copy of the evaluator. With `--bootstrap`, `paired.json` gives Ours minus each requested comparator in percentage points. Table 4B reports four of these comparisons. The 1,000 paired draws use seed 20261023, a fixed identity assignment and equal weights for scenes.

| CLI method | Configuration |
| --- | --- |
| `appearance` | Scene-centered descriptors, fragment repair and average linkage |
| `base` | Appearance plus geometric links on nominal time |
| `sync` | Base with window-based clock correction |
| `prior`, `prior-tuned` | Nominal time with the fixed or independently selected prior |
| `ours` | Clock correction, geometric links and the original heading × travel-time score |
| `heading`, `time` | Clock correction with only one factor of the prior |
| `verified` | Retrospective diagnostic that filters clock corrections |
| `clm`, `clm-sync` | Adapted camera link model on nominal or corrected time |
| `hybrid` | Prior followed by the adapted camera link model |
| `oracle` | Reference using labeled same-identity transits from the scene being evaluated |

All rows apply the [shared output policy](configs/output_policy.json) fitted on development scenes. The CLM adaptation shares the VeRi appearance model and ranks up to k destination cameras per source. It differs from the published system that uses known camera order. The oracle requires `--evaluate` and is excluded from ordinary inference.

## Timing diagnostics

```sh
python run.py --scenes S01 S03 S04 S02 S05 --methods ours --out outputs
python diagnostics/audit_windows.py --out outputs
python diagnostics/lag_interpolation.py --scenes S01 --cityflow dataset/CityFlow --tracking tracks --features features --out outputs
```

The audit counts triangles whose three offsets are accepted in one window and checks how often graph component membership changes. The interpolation comparison uses S01 labels to evaluate the same pairs at the same locations with two time models. The window estimates are shared across the models.

## Sensitivity checks

Apply one perturbation at a time. The following examples select one condition from each development experiment.

```sh
python run.py --scenes S01 --inject c001 step 5 --evaluate --out outputs/step
python run.py --scenes S01 S03 S04 --refit-px 0 --evaluate --out outputs/refit
python run.py --scenes S04 --drop 6 --methods base ours clm --evaluate --out outputs/drop6
python run.py --scenes S01 S04 --duration 60 --tracking tracks60 --features features60 --methods base ours clm hybrid --evaluate --out outputs/short
```

- `--inject` adds a constant error or a step beginning at the camera midpoint. The study used constant errors of ±2, ±5 and ±10 s, and steps of +5 and +10 s.
- `--refit-px` uses a 5 × 5 grid, even at zero noise. Use 2, 5, 10 or 20 with `--draw` 0, 1 and 2 for the nonzero conditions. Omit the option to use the supplied calibration directly.
- `--drop` selects one of ten seeded subsets for S01 or S04. Indices 1–5 omit 20% of cameras and 6–10 omit 40%. Use the complete camera metadata for both scenes to reproduce the sampling sequence.
- `--duration` sets the evaluation cut. Supply tracks and descriptors regenerated on the first 60 or 120 seconds of scene time. Reusing the full recording would leak future observations. At 60 s only S01 and S04 enter the reported mean because S03 has a single eligible identity.

## Results and scope

The [results directory](results/) contains aggregate measurements from the study. The portable runner replaces internal experiment orchestration and reads tracklets and descriptors directly. It preserves the frozen association settings. The historical output-policy sweeps used earlier identity assignments at 0.85. Their aggregate effects in Table 8 cannot be added to the main gain at 0.50. The release includes the policy operations, grids and fitting functions in [output_policy.py](semantic_vehicle/tools/output_policy.py).

For S02 and S05 the mean IDF1 was 45.59 for Base and 48.89 for Ours. Both scene-specific intervals for this difference include zero. Both validation scenes informed earlier development decisions. These results leave transfer to new sites open. The verification rule rejected all evaluation corrections. Heading alone matched the full prior on average on the three development scenes. Interpolation uses future observations, and the CPU measurements cover offline association only.

The released entry point was checked against the study's cached S02 inputs. It matched all eight reported IDF1 scores, all reported IDP and IDR values, and the four paired S02 confidence intervals. The full two-scene experiment is computationally expensive, especially on S05.
