# Do protected equation revisions improve forecasts?

[Interactive trajectories](../output/orion-matched-20261218/REPORT.html) · [Event scores](../output/orion-matched-20261218/events.csv) · [Forecast summary](../output/orion-matched-20261218/scores/summary.json) · [Work and decision](../output/orion-matched-20261218/scores/comparison.json) · [Revision algorithm](PHASE_C_SELECTIVE_EDITS.md)

## Decision on December 18, 2026

**Retain the current pipeline.** Enabling one graph-selected revision slightly improved mean NMSE on issued forecasts, from 0.01365143 to 0.01365070 (0.0053%). T2-easy disposal and its worst event both got worse. These are two failures of the acceptance rule fixed before scoring. The extra work did not increase coverage or reduce the number of events with missed extrema. Keep the edit in research mode. No production selection, benchmark, prompt or evaluation policy changed.

## What was compared

The starting point is the [protected rehearsal](PHASE_C_PROTECTED_REHEARSAL.md) with five benchmarks, each run on four training complements and once on all training events. Reusing the exact recorded construction, fits, reviewed pathways, selection and fallback decisions isolates the effect of revision. This holds parent breadth fixed. A different construction search is a separate experiment.

* **Current** uses the original locked export, unchanged.
* **Refit only** allows the same existing equations to compete again with a protected two-start fit on warning cases. Both starts must pass and improve the target beyond the required margin. The six warnings kept their original models. The control therefore reproduces every original prediction.
* **With revision** pays for that identical refit from its own allowance. When the control is sufficiently reliable, rank zero-initialized curvature, product and memory terms by the extra improvement available beyond the original parameters under the same constraints. Fit at most one nominated term. Compare the worse revised start against the better unchanged fit and the lock. Preserve the control if any required check fails. There is no search through alternatives after rejection.

The trigger is a confirmed warning. Across the 25 decisions there were 11 ordinary routes, six warnings and eight abstentions. All arms preserve the routes. For scalar warnings the target is the worst fitting event. For multiple outputs, use the largest output NMSE, prioritizing unexposed events when protecting a matched input intervention. Preserve individual-event losses, late errors and the applicable waveform, extrema, contrast and mechanism checks. Repeat sensitivity and verify that the exported model reproduces the accepted replay. Weak sensitivity leaves parameter recovery unresolved.

The runner reconstructs the fitting subset from the locked release, checks its digest and locks all 25 decisions before the scorer sees omitted outcomes. Each omitted forecast receives the public inputs and allowed initialization. Full-training choices do not contribute forecast scores. Official validation and test remained closed. These training folds have a development history. The comparison is paired and descriptive, with no claim of statistical noninferiority.

## Matched budget and actual cost

All policies share the exact historical work of 158,788 search calls and 9,252 sensitivity calls. The historical search total already includes probes and retry costs. These units differ from the added rollout batches below.

On each warning the refit and revision policies each have **one** allowance of 1,024 rollout batches and 300 process CPU seconds, whichever runs out first. Each fit has the same two deterministic starts and up to 220 calls per start. The common coordinates start identically. A worker meters all calls to the rollout engine, including failed calls, screening, both fits and training verification. CPU time also covers algebra, derivatives and constrained subproblems. No budget reset, transfer between decisions or extra retries are allowed. The unchanged baseline stops at the common checkpoint. The instrumented refit is the active control. The ceilings match. Early stopping leaves actual expenditure unequal.

| Warning | Refit batches | Revision batches | Refit CPU s | Revision CPU s | Revised policy decision |
|---|---:|---:|---:|---:|---|
| CSTR-hard fold 0 | 99 | 362 | 1.50 | 5.14 | Product of feed and jacket feed temperatures |
| CSTR-hard fold 1 | 98 | 357 | 2.15 | 7.71 | Product of temperature and feed temperature |
| CSTR-hard fold 2 | 100 | 100 | 1.59 | 1.59 | Control missed timing guards, keep original |
| CSTR-hard full | 105 | 264 | 2.70 | 8.11 | Edited second terminal differed from retained fit, keep original |
| T2-easy fold 1 | 120 | 973 | 14.66 | 139.47 | Glucose × recent meal memory in insulin |
| T2-easy full | 139 | 973 | 32.53 | 269.77 | Same interaction, scaled on the full subset |
| **Total** | **661** | **3,029** | **55.13** | **431.80** | **Four changes, three scored folds** |

Revision totals include the control. Do not add the columns. The two active arms evaluated 6,553 and 38,651 trajectories respectively because batch sizes vary. Revision used 376.66 more CPU seconds than the refit control across all six warnings. The timings exclude loading shared locks, process startup and independent post-lock scoring. No decision hit a limit. The experiment does not show what an alternative control with extra restarts could achieve by using the remaining time.

## Omitted-event results

Each event contributes its mean post-initial squared error normalized by the fitting subset's per-output scales. The aggregate weights issued events equally. Abstentions count toward coverage only. The rule requires identical coverage and verified pathways, no new failure, no worse mean, worst event or output mean in any task, and no increase in missed extrema. A task with zero forecasts provides no evidence of accuracy.

| Benchmark | Issued / expected | Current and refit NMSE | Revision NMSE | Better / worse / tied |
|---|---:|---:|---:|---:|
| Coupled basins | 6 / 6 | 0.00001252085 | 0.00001252085 | 0 / 0 / 6 |
| CSTR-easy | 16 / 16 | 6.41941e-8 | 6.41941e-8 | 0 / 0 / 16 |
| CSTR-hard | 16 / 16 | 0.034077475 | 0.034077193 | 6 / 2 / 8 |
| T2-easy | 4 / 16 | 0.007011054 | 0.007004536 | 2 / 2 / 0 |
| T2-hard | 0 / 16 | — | — | — |
| **Total** | **42 / 70** | **0.013651428** | **0.013650700** | **8 / 4 / 30** |

All three arms had zero failed forecasts, 17 verified non-abstaining decisions including full fits, ten issued events with missed extrema and three complete panels passing review. CSTR-hard's worst event, `train_010`, remained at 0.31443148. Its fold never passed the unchanged control guards. T2-hard never supplied an eligible model. Of the 28 abstentions, 16 lacked schedule evidence in the retained subset and 12 had no eligible fit. A warning-triggered revision cannot remedy this coverage gap.

### Where the T2 guard failed to generalize

| T2-easy metric | Current and refit | Revision | Relative change |
|---|---:|---:|---:|
| Glucose | 0.00584748 | 0.00584391 | −0.061% |
| Insulin | 0.00968575 | 0.00963925 | −0.480% |
| Disposal | 0.00549994 | 0.00553044 | **+0.555%** |
| Worst event (`train_008`) | 0.01207958 | 0.01209028 | **+0.089%** |

The added interaction is in the insulin equation. Insulin feeds a delayed state (`autoM1`), which enters both insulin and disposal. Glucose also enters disposal directly. The disposal formula stayed the same, but its fitted gains, inputs and the memory rate changed during joint fitting. On the 12 fitting events, disposal NMSE fell from 0.00839812 to 0.00839593. On the four omitted events insulin improved four times, while disposal worsened on `train_001`, `train_007` and `train_008`. On `train_008`, disposal NMSE rose by 0.00005091, exceeding the combined glucose and insulin gains of 0.00001879. The mean absolute insulin peak timing error stayed at 12.67 minutes. Thus a training safeguard can hold even as the corresponding forecast metric worsens. A causal attribution to the new coefficient alone would require further controls.

All four forecasts came from one fold. The sole administered-insulin event (`train_015`) and its control were in the fitting subset. There is no test of an unseen infusion here. Both T2 edits reached the local gain limit (0.1) and both retained weak parameter sensitivity. These results do not justify moving the limit or choosing a subset of edits using these outcomes.

**Next prospective comparison.** Keep the baseline. Test whether improvements and downstream protections persist across resampled fitting events before admitting an edit. Keep unique intervention pairs together and mark unsupported checks as unresolved. Charge that work to the same budget. Keep selection separate from the outer omitted events, and evaluate a newly fixed rule on fresh development cases. Independently address the parent and evidence bottlenecks behind the 28 abstentions.

## Reproduction

From this checkout with the existing training-only rehearsal and its public training assets, use the following commands. Repeating them verifies and resumes sealed decisions and scores. Use a fresh output directory for changed code or policy. The operator may vary worker count without changing the per-worker limits.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pr=output/protected-rehearsal-20261217/rehearsal
dest=output/orion-matched-20261218
.venv/bin/python -m scripts.run_matched_revisions --source "$pr" --out "$dest/fit" --workers 5
.venv/bin/python -m scripts.score_matched_revisions --source "$pr" --root "$dest/fit" --out "$dest/scores"
.venv/bin/python -m scripts.report_revision_comparison --root "$dest/fit" --scores "$dest/scores"
```

The sealed content identifier of the decision lock starts with `56d4e170d35e` and the score summary with `4f791269acdd`. Resuming reproduced the lock, score summary and comparison hashes. Fresh CPU timings will differ.
