# Independent matched stress evaluation

December 19, 2026. This is an independent synthetic evaluation of the [three preregistered policies](PHASE_C_GRAPH_MATCHED_PROTOCOL.md). It uses a disjoint set of twelve small noiseless systems with twelve training events and four omitted events per system. Every arm receives the same training and evaluation events. No official validation or test events enter this comparison.

## Independent registration

The evaluator prepared the systems without invoking any constructor or fitting algorithm. The design intentionally varies the difficulty of the dynamics. This is a purposive stress test with no assumption of exact representability. The generating equations and omitted responses remain private. All public packets passed the grammar, disjoint-event and layout checks. For each input with a required effect, at least one matched training pair exhibits a change in the corresponding output. Separate integrations, restarted at each change in input, agreed within 1.93e-10 in absolute output units. Regeneration reproduced the protocol digest.

* Evaluator protocol SHA-256 `bc63ec7b5d9683a4082135420f9fcb85bb12870867057959260643816024aaef`
* Frozen model release `1b06050bbb945991888c9d89ad68f1e1f6e80382`
* Matched comparison driver `faf07e16f20532e1ebf95de4bece0dab772dcff9`

## Scoring rule

Accept one simultaneous receipt covering all three arms. Verify the decision seals, public inputs and event identifiers, then replay the chosen exports from prediction signals alone. Bind all prediction files and statuses before reading the hidden answers. Each arm gets one primary forecast per event or an explicit abstention or failure. Keep every warning attached to its arm. No re-selection or refitting is allowed.

The [second challenge convention](PHASE_C_ORION_BLIND_TRANSFER.md) applies unchanged. For each target divide the mean squared error, including the initial sample, by the population variance pooled over all samples of the twelve training events. Average targets equally within an event, then average events equally within a case. Report an aggregate mean across all cases only with full coverage. Otherwise report the denominator of the complete-case subset. A descriptive pass requires four valid forecasts and a case mean of at most 0.10.

For paired comparisons restrict case means to cases complete in both arms. For the three-way comparison require completion by all three. An empty intersection has no defined loss. Retain raw errors. Only the descriptive lower, higher and tied case counts use the registered tolerance of 1e-10 plus 1e-6 times the larger case mean. The policies have nested search allowances, so the comparison measures the benefit of offering the additional search. It cannot isolate efficiency at equal computational cost.

## Results

**The continuous search issued 40 of 48 forecasts. Allowing residual edits left coverage unchanged and slightly increased mean error on the same ten complete systems.** All twelve systems were attempted by all three policies. There were no failed numerical forecasts and no violations of the measured initial or declared sign checks among issued forecasts.

| Policy | Ordinary | Warning | Abstained | Failed | Complete systems | Passed | Mean on complete systems | Worst system mean | Worst issued event |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 0 | 0 | 48 | 0 | 0/12 | 0/12 | — | — | — |
| Continuous without edits | 28 | 12 | 8 | 0 | 10/12 | 9/12 | 0.052992 | 0.403800 | 1.49656 |
| Final | 28 | 12 | 8 | 0 | 10/12 | 9/12 | 0.053310 | 0.403800 | 1.49656 |

No policy has an error defined over all twelve systems. The fixed policy reported no adequate equation within its budget on every case. Consequently there is no paired loss comparison with that policy. The continuous policies increase coverage by 40 forecasts over the fixed rule. The identical training and evaluation events make this a matched comparison, unlike comparisons between the earlier challenges.

### Results by system

The fixed policy always abstained. The two continuous policies issued the same routes. An issued route covers all four events. Each row represents one independent evaluation unit. Dashes mean no forecast.

| System | Route | Continuous mean | Final mean | Continuous worst | Final worst | Pass |
|---|---|---:|---:|---:|---:|---|
| beryl | Ordinary | 2.09221e-5 | 2.09221e-5 | 3.26303e-5 | 3.26303e-5 | Yes |
| cinder | Warning | 0.004551 | 0.004551 | 0.009127 | 0.009127 | Yes |
| elm | Warning | 0.403800 | 0.403800 | 1.496558 | 1.496558 | No |
| hazel | Ordinary | 7.65365e-19 | 7.65365e-19 | 1.62733e-18 | 1.62733e-18 | Yes |
| loam | Ordinary | 0.074745 | 0.074745 | 0.273351 | 0.273351 | Yes |
| marsh | Abstained | — | — | — | — | No |
| pearl | Ordinary | 0.000862 | 0.000862 | 0.003098 | 0.003098 | Yes |
| quartz | Warning | 0.025789 | 0.025789 | 0.088324 | 0.088324 | Yes |
| reed | Ordinary | 1.16392e-21 | 1.16392e-21 | 2.69274e-21 | 2.69274e-21 | Yes |
| spinel | Ordinary | 0.020153 | 0.023332 | 0.039974 | 0.049966 | Yes |
| talus | Abstained | — | — | — | — | No |
| willow | Ordinary | 2.28465e-21 | 2.28465e-21 | 4.98449e-21 | 4.98449e-21 | Yes |

Both continuous policies declined marsh and talus because no joint fit was verified within the search budget. That leaves the cause of failure unresolved. The cinder warning reports multiple competitive supports and an incomplete local search. Elm and quartz report incomplete local searches. Elm is the only fully forecast system above the mean cutoff. Its four event NMSEs are 1.49656, 0.001646, 0.001874 and 0.115124. Loam illustrates why a passing case mean still warrants reporting the worst event. Errors below numerical integration uncertainty should be read as negligible.

### Where the edits mattered

Nine of ten paired system means tied exactly. Spinel was the only case whose selected model and submitted forecasts differed. Both arms retained an ordinary route. The revised fit was more complex, growing from five to six terms and from structural cost 12 to 15. No selected model became simpler.

| Spinel event | Continuous NMSE | Final NMSE | Final minus continuous |
|---|---:|---:|---:|
| `train_012` | 0.039974 | 0.034450 | −0.005524 |
| `train_013` | 0.000867 | 0.008069 | +0.007201 |
| `train_014` | 0.001654 | 0.000842 | −0.000811 |
| `train_015` | 0.038116 | 0.049966 | +0.011850 |

Across 40 common forecasts, 36 predicted arrays were identical, two errors fell and two rose. The paired mean increased by 0.00031791. The worst issued event was unchanged. All 12 systems used the continuous extension. The prefix recorded 144 rollout fits and 2,486 known evaluations. The final policy included these same trials plus 48 revisions, bringing the total to 192 fits and 3,594 known evaluations. The receipts recorded zero unknown evaluations. These are nested counts from a single construction per system. They exclude the shared fixed search and do not measure wall time.

### Interpretation

This set supports the value of offering the continuous extension. It provides no evidence that the extra residual edits improved prospective accuracy. One changed model cannot settle the usefulness of revision in general. Keep the result for the frozen final policy. Choosing the prefix retrospectively would turn this challenge into development data.

## Verification

The independent evaluator verified all 36 case decisions, 144 outcome slots and five submitted file hashes before grading. Replaying the locked exports reproduced the 80 submitted numerical forecasts exactly. A second score implementation using population variances and independent summation verified the case means and maxima within relative tolerance 1e-12. No generating equations or omitted readings are included in these records.

| File | SHA-256 |
|---|---|
| Locked decisions | `e4fdf37e8ff240b93ca1c2100049813f326f1ea0ff73dcffacdebf2406c22c96` |
| Simultaneous receipt | `2b8e285b9f80405762625ed6cf94882aef6093fbc6a3638828ef14cf02f2170c` |
| Fixed forecasts | `cdfd09732c3cf09e520593fee06b11c86ad449ed78a7765bb60026a2c51296db` |
| Continuous prefix forecasts | `75f77c1e2d76856282048b323da73dec31d2db8d7d9882885624846c334c52a7` |
| Final forecasts | `098a4e42a2f580e168294b05b39c8f96351c672dd662e5db5ec075caf52a9e33` |
| Verification | `4f4a6b47b35485141507d9ab34db8646fa7116bf09b057f85cb8f216defe5f54` |
| Scores | `8b5f24091e1ce8bd07b381f0caaae55eb69f1aaf36fddcdd1d61aa29881dca29` |
| Event score ledger | `112d80e818860ce7f535731edf16a56305a93edf12034df4cb330e35bfac0479` |

The local ledger at `output/orion-freeze-20261219/blind-3/event-scores.csv` includes all 144 slots. The route `original` means ordinary issuance. Blank NMSE entries indicate abstentions. The ledger contains no target readings.
