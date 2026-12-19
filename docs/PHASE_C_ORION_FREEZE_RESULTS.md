# Protected fitting and recovery on omitted training events

December 19, 2026. [Protected procedure](PHASE_C_ORION_PROTECTED_FIT.md) · [Optional signed procedure](PHASE_C_ORION_SIGNED.md)

## Decision

Keep the conservative eligibility checks. The automated recovery expands coverage on T2 hard and improves mean CSTR-hard error. It does **not** establish complete coverage on either T2 panel or a uniform improvement on each event. Three of five panels pass before and after recovery. Keep this development procedure separate from a final evaluation.

## Design

The primary comparison uses the default public constructor and [frozen fitting API](../scripts/orion_fitting.py), committed as `cd751f16`. Each of five public releases contributes a full-training fit and four fits on complements of disjoint groups of whole events. For each complement both arms use the same initial protected search. The second arm can spend additional computation only on its registered recovery branches. This comparison measures the incremental value of those branches. It does not compare equally budgeted optimizers.

The 25 decisions were locked before computing any omitted-event scores. These are prospective decisions on a previously studied development set. No official validation or test outcomes were used. The full-training export has no role in fitting any complement. All forecasts use measured initial targets and supplied signals only. Within an event, the scorer averages target mean squared errors normalized by the respective fitting scales squared. Across events, each issued forecast has equal weight. A complete pass requires a full-training export, a forecast for every omitted event and mean NMSE at most 0.10. Warnings remain visible and do not certify accurate coefficients.

## Results

Means and maxima in the table use issued forecasts. A dash indicates zero coverage. A full-panel mean is undefined with missing forecasts.

| Panel | Issued before → after | Mean NMSE before → after | Worst after | Warnings after | Full-training route after | Pass |
|---|---:|---:|---:|---:|---|---|
| T2 hard | 0 → 8 of 16 | — → 0.087553 | 0.34712 | 8 | Warning | No |
| T2 easy | 4 → 4 of 16 | 0.035111 → 0.035111 | 0.12276 | 4 | Warning | No |
| CSTR hard | 16 → 16 of 16 | 0.018077 → 0.011254 | 0.079534 | 12 | Warning | Yes |
| CSTR easy | 16 → 16 of 16 | 6.05e-8 → 6.05e-8 | 2.11e-7 | 0 | Ordinary | Yes |
| Coupled basins | 6 → 6 of 6 | 1.003e-5 → 1.003e-5 | 1.879e-5 | 0 | Ordinary | Yes |

Coverage grew from 42 to 50 of 70 events. Every previously issued forecast remained covered. Of the 42 shared forecasts, 10 improved, 30 tied and 2 worsened. No issued rollout failed. The new eight forecasts have no paired baseline errors.

### T2 hard and easy

On the hard tier, both supported folds and the full-training fit selected the extra input memory followed by the quadratic pulse response. The fitter adds a filtered input pathway, then permits both linear and quadratic contributions from a cascade of filtered pulses. The second-degree term lets the shape change with input amplitude. Each new forecast retained a repeated feature warning.

On both tiers, one complement removes the only active administered input and another removes its matched control. The algorithm abstains on those entire complements. This accounts for 16 of 20 missing events. T2 easy also has a complement in which no tried fit cleared all checks, accounting for the other four. There is no basis for interpreting a missing-control abstention as evidence against an equation.

On this release the isolated 150 g input is `train_005`. On T2 hard it accounts for 49.6% of the total issued NMSE. The observed insulin peak is 583.1 at minute 95. The model reaches 504.1 at minute 85. The largest insulin shortfall is about 159.4 at minute 35. Glucose peaks at minute 68 instead of minute 60 and is about 34.5 too low by minute 266. The respective insulin and glucose NMSEs are 0.5125 and 0.1818. On T2 easy this event accounts for 87.4% of the error on the four issued events. It is unsafe to infer typical extrapolation quality from the mean alone.

### CSTR hard

The conditional recovery selected bounded state feedback with state–input products on three warned folds and the all-training fit. The new terms use squared and cubed transformed temperature, plus products with transformed inputs. Coefficients are refitted jointly. These results measure the combined edit and refit. They do not identify one term as the cause.

| Event | Before | After | Diagnostic |
|---|---:|---:|---|
| `train_005` | 0.064029 | 0.000216 | Mean signed temperature error falls from +1.328 to +0.046 |
| `train_006` | 0.079534 | 0.079534 | Strict original acceptance kept the same model. The maximum overprediction is 2.269 at time 25.1 |
| `train_000` | 0.000015 | 0.000080 | The maximum absolute error rises from 0.142 to 0.264 |
| `train_001` | 0.004107 | 0.006912 | Maximum absolute error falls from 1.859 to 1.386 while the mean signed error shifts from −0.167 to +0.326 |

The average improvement is 37.7%. The largest remaining error is unchanged. A future comparison could test whether repeated signed bias on **inner training omissions** should trigger a challenger even for an otherwise accepted model. That policy was not used here. No omitted trajectory should decide whether its own model is revised.

## Cost and receipts

The protected baseline used 159,333 search evaluations, including ordinary retries, probes, restricted searches and confirmations. It logged 10,126 sensitivity calls separately. The additional 26 recovery arms logged 2,753 optimization calls, 2,586 sensitivity calls, 3,173 projection rollouts and 256 scan points. Four rejected numerical attempts returned no optimizer count. These counters have different units and some stages are nested. They should not be added into an equivalent total. Elapsed time summed over fits was 3,874 seconds in the initial search and 1,914 seconds for the remaining stages, including baseline confirmation and recovery. Concurrent intervals overlap.

* Root `output/orion-freeze-20261219/study`
* Decision digest `b5d0c93cf3396752e7d5fb4d88f52ef4aaa896df24e87a61b4f24bb050ac4985`
* Score digest `fb7e0f6a0019e7b0a6d0967663eb81ee75f32117048cb14ab77de4e1a2f68061`

## Isolated amplitude stress check

The separate [schedule-only rule](../scripts/orion_amplitude.py) was committed as `e65d6e6c` before scoring. Two public releases qualified. Each stress fit retained 15 events and omitted only `train_005`. The largest matched input rate was 30, compared with 24 for the next largest. Both protected baselines abstained after fitting. Recovery issued both forecasts with warnings.

| Panel | Four-fold NMSE on this event | Isolated omission NMSE | Glucose | Insulin | Disposal | Predicted insulin peak |
|---|---:|---:|---:|---:|---:|---:|
| T2 hard | 0.34712 | 0.46690 | 0.36690 | 0.56690 | — | 512.6 at minute 86 |
| T2 easy | 0.12276 | 0.12693 | 0.11442 | 0.14627 | 0.12009 | 606.0 at minute 83 |

The observed insulin peak was 583.1 at minute 95. The discrepancy persists when the other three omitted events are returned. Different complements can change the selected model and normalization, so this comparison cannot isolate the effect of more data. Both fits remain above 0.10 on this specific event. These two stress forecasts do not enter the primary coverage count. The work summed to 14,551 primary evaluations, 940 added optimizer calls and 757 elapsed seconds over the two fits. Score digest `181303cbafd99e4f459544e27af8e49d82f922c73112cabaeb7d2b6185bc865f`.

## Separate comparison for unspecified target signs

The public graph constructor had stopped at the target-domain check on eight packets. The [optional fitter](PHASE_C_ORION_SIGNED.md) uses the same registered assignments and graph callback. It permits explicit `unspecified` domains alongside declared positive or nonnegative targets. It checks admissibility again after removing inactive graph dependencies. This comparison uses the graph callback and a smaller search than the five-panel study. Keep the two inventories separate.

| Packet | Full-training route | Issued | Mean NMSE | Worst NMSE | Pass |
|---|---|---:|---:|---:|---|
| Anonymous T1 canonical easy | Ordinary | 16/16 | 0.003024 | 0.01272 | Yes |
| Anonymous T1 canonical hard | Ordinary | 16/16 | 0.002186 | 0.01035 | Yes |
| Anonymous T1 perturbed easy | Ordinary | 16/16 | 0.007656 | 0.06196 | Yes |
| Anonymous T1 perturbed hard | Ordinary | 16/16 | 0.009464 | 0.05388 | Yes |
| Device functional | Warning | 16/16 | 0.11939 | 0.43011 | No |
| Device opaque | Warning | 16/16 | 0.11939 | 0.43011 | No |
| Anonymous T2 canonical easy | Abstain | 0/16 | — | — | No |
| Anonymous T2 perturbed easy | Abstain | 0/16 | — | — | No |

All 96 issued forecasts replayed. The two device presentations produced identical aggregate errors and 32 warning events. They should not be treated as independent demonstrations of transfer. The 32 abstained events came from mixed-domain T2. Half were in folds without the administered-input contrast. In the other four folds and two full fits, two fits never passed checkpoint replay and four failed terminal agreement. The fitter retained the nonnegative-channel requirements. Neither a numerical abstention nor a warning implies a diagnosis of the equations.

All 40 fits together logged 87,931 search calls, including 13,167 retry calls, and 8,040 separate sensitivity calls. Summed elapsed time was 1,903 seconds. The fitter and comparison are in commit `141c7f3c`.

* Root `output/orion-freeze-20261219/signed`
* Decision digest `c09a2c0d8737a3b6eb41a24d2d31f0e0a9a38b5b083890e142b77634f0a572a6`
* Score digest `2e1153d4da7c8180ee694357b8fef568bf19fe0358ac220ec8240aeeac729dc0`

The agreement gate separates checkpoint quality from termination. In the full perturbed mixed-domain T2 fit, one candidate's two pooled retries both terminated at NMSE 0.01483. The finer protected stages returned similar rounded errors but exhausted their 166-call allowances without confirming either terminal. In the full canonical case the two parents both failed the resolution check even on retry. The first case motivates more protected optimization. The second needs a resolution investigation. Neither provides evidence for automatic structural revision on its own.

The protected decisions, amplitude choices and signed lock reproduced from their checkpoints. Recomputing each set of scores gave identical receipts. These checks demonstrate deterministic resume and scoring on this machine. They are not independent from-scratch replications.

### Additional replay checks

Reversing the prediction batch preserved each of the 96 issued signed-route forecasts exactly. Recomputing per-channel NMSE after the initial sample agreed with the ledger to within 1e-10. In each device presentation, 15 of 16 forecast curves attained both signs on the sampled grid, compared with 16 of 16 observed curves. On `train_015` the forecast maximum was −0.302 and the observed maximum was +0.818, despite a low NMSE of 0.03017. On the worst event, `train_008`, the respective minima were −6.59 and −9.52. The 64 anonymous T1 forecasts stayed positive on the sampled grid even without an imposed sign. A future criterion could check whether the observed range spans a scientifically meaningful threshold in addition to reporting aggregate error.
