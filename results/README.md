# Aggregate CityFlowV2 results

These files summarize the recorded experiments. IDF1, IDP and IDR are percentages. Differences (`_pp`) are percentage points computed before rounding. Blank fields represent unavailable or inapplicable values.

S01, S03 and S04 are development scenes. The final comparison gives equal weight to S02 and S05, the official validation scenes. Earlier experiments used both scenes, so these results cannot establish transfer to an unseen site. The label `test_pooled` in Table 5 refers to these two scenes. For the separate official test scene, see the [S06 results and export guide](../supplement/S06.md).

| File | Interpretation |
| --- | --- |
| [Table 3](table3_components.csv) | IDF1 change from Base. The fixed prior uses the parameters of Ours. The tuned prior uses separate development selection. Verification disabled all corrections on S02 and S05, giving the fixed prior results on those scenes. |
| [Table 4A](table4a_scores.csv) | Absolute scores. All configurations use the same output policy. Oracle topology uses ground truth. |
| [Table 4B](table4b_paired.csv) | Ours minus each comparator. The 95% intervals use 1,000 paired bootstrap replicates with fixed identity assignments (seed 20261023). They can understate uncertainty. Both scene intervals against Base include zero. |
| [Table 5](table5_topology.csv) | Gain over Base divided by the oracle gain, in percent. Pooled shares divide summed gains. The S03 denominator is too small for a useful scene share. |
| [Table 6](table6_robustness.json) | At 60 s only S01 and S04 contribute because S03 has one eligible identity. The 0 px noise control refits homographies. The full recordings use the original calibration. |
| [Table 7A](table7_ablations.csv) | R denotes the full prior with synchronization. The last column gives R minus each single-factor variant on the development scenes at a linkage threshold of 0.50. |
| [Table 7B](table7b_validation.csv) | Validation contrasts at fixed settings. Differences are Ours minus the variant. The raw JSON uses the reverse sign for these two contrasts. |
| [Table 8A](table8_output_policy.csv) | Isolated ranges and cumulative scores from an earlier appearance linker with assignments fixed at a threshold of 0.85. The main comparison uses the selected output rules throughout. |
| [Table 8B](table8b_policy.csv) | Ordered policy steps at 0.50, with the mapping held fixed for each method. See [individual](../supplement/sensitivity.json) and [grouped](../supplement/blocks.json) paired analyses. |
| [Table 9](table9_synthehicle.csv) | Timing results by town and condition. The report takes the unweighted mean of the five town errors for each condition. [Protocol](../supplement/synthetic_protocol.txt) and [summary](../supplement/synthetic_summary.json). |
| [Table 11](table10_timing.csv) | Original filename retained after table renumbering. Elapsed seconds for offline association stages on a single CPU process. Timings exclude detection, within-camera tracking and feature extraction. CLM learning applies only to configurations using CLM. |

The original Table 6 JSON contains the S01 clock perturbation subset. [Additional diagnostics](additional_diagnostics.json) give the S01 and S04 losses by perturbation type, endpoint-speed checks across scenes, and alternative weights for the main comparison. These checks do not change the selected model.

## Timing diagnostics

[Interpolation](lag_interpolation.json) compares the same 89 S01 pairs before enforcing monotonicity and rounding. The lag arrays follow `model_order`. The three counts give linear interpolation wins, ties and nearest-center wins, respectively.

[Window audit](audit_windows.json) distinguishes candidate triangles from triangles with all three offsets accepted in the same window. A change in connected-component membership can move the reference clock. It does not demonstrate a physical clock jump.
