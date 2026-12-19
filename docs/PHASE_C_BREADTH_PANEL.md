# Does searching more starting equations improve the forecasts?

[Pool and screening procedure](PHASE_C_PARENT_BREADTH.md) · [Protected reference](PHASE_C_PROTECTED_REHEARSAL.md) · [Score ledger](../output/orion-breadth-20261218/scores/summary.json) · [Work and safeguards](../output/orion-breadth-20261218/scores/costs.json)

**Keep the protected pipeline.** Expanding the initial search alone did not recover any of the 28 previously unserved events. Six parents produced exactly the same 26 event scores as two and used 28% more solver calls. Twelve and 24 lost four CSTR-hard forecasts and slightly increased the mean error on coupled basins.

| Search | Basin | CSTR easy | CSTR hard | T2 easy | T2 hard | All issued | Verified fits including full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Protected pipeline, separate reference | 6/6 | 16/16 | 16/16 | 4/16 | 0/16 | 42/70 | 17/25 |
| 2 parents | 6/6 | 16/16 | 4/16 | 0/16 | 0/16 | 26/70 | 11/25 |
| 6 parents | 6/6 | 16/16 | 4/16 | 0/16 | 0/16 | 26/70 | 11/25 |
| 12 parents | 6/6 | 16/16 | 0/16 | 0/16 | 0/16 | 22/70 | 10/25 |
| 24 parents | 6/6 | 16/16 | 0/16 | 0/16 | 0/16 | 22/70 | 10/25 |

All issued forecasts completed. Comparing the means over each search's own issued forecasts would favor abstention on difficult cases. The table below instead compares the same events within each row. Dashes indicate that no forecast was available for that row.

| Events | Count | Protected | 2 or 6 parents | 12 or 24 parents |
|---|---:|---:|---:|---:|
| Coupled basins | 6 | 1.25208e-5 | 1.25208e-5 | 1.26968e-5 |
| CSTR easy | 16 | 6.41941e-8 | 1.04694e-7 | 1.04694e-7 |
| CSTR hard, fold 3 | 4 | 0.0144763 | 0.0144763 | — |

## Why the wider search lost forecasts

**CSTR hard.** The winner in [fold 3](../output/orion-breadth-20261218/search/cstr-hard/fold-3/summary.json), `p02`, survived screening at every width. With two or six parents, the two pooled starts converged after 554 and 488 evaluations. The protected solves used another 190 and 191. At width 12, each pooled start stopped at 376. At width 24, each stopped at 293. Neither bounded retry established terminal agreement. Width 24 even had slightly *lower* checkpoint training NMSE, 0.005182 versus 0.005216. The change in per-stage allocation cost the forecasts for `train_000`, `train_002`, `train_006` and `train_015`. Even the 1,502-call cap at width 12 exceeds the 1,423 total calls the successful runs used. Reserving effort for later stages can leave the first stage short.

**Coupled basins.** All 24 equations shared one dependency graph per subset. The wider search selected `p07` in three of four folds and on the full dataset. It estimated the upstream overflow exponent in a common transfer subtracted from one basin and added to the other. The two-parent winner `p01` fixes this exponent at 1.5. The full fit estimated 1.4955 and reduced training NMSE from 8.23836e-6 to 8.09183e-6. Of the six omitted events, two improved, two worsened and two tied. Mean NMSE increased 1.41%, a small absolute change of 1.76e-7. The data provide little support for releasing the extra degree of freedom.

**CSTR easy.** The same repaired `p01` won all five subsets at every width. Its first legal repair passed the strict checks. All widths gave identical scores, with errors very small but consistently higher on average than the full protected procedure. This comparison cannot isolate the effect of later repairs. The [decision graph](PHASE_C_REVISION_PATHS.md) shows where the existing procedure restored the required jacket-feed path.

**Later safeguards matter.** In the two-parent search, the three other CSTR-hard folds and the full fit each had at least one original finalist that passed a separate warning audit. The existing procedure requires a later revision round before using this route. The strict parent search deliberately omitted it. The T2 search also used just the first legal repair per incomplete parent. The protected model can combine a direct response and a delayed response. We have not tested a broad search with the complete later repair menu.

## Comparison

Each of five tasks has four groups of omitted training events and one fit on the complete training set. A parent is a candidate system of equations before numerical fitting. Each search starts with the same two proposals and can see the first 2, 6, 12 or 24 distinct parents of one deterministic pool. Wider searches spend more on initial screening, leaving fewer evaluations per finalist. The experiment measures this tradeoff at a fixed **8,000 solver evaluations per search and fitting subset**.

The two-parent search is the matched comparator. The separate protected pipeline supplies a reference for what would be lost by deploying any of the four searches on its own. It includes later response repairs and a way to retain a verified fit with a feature warning. The width comparison ends earlier, at strict admission of a finalist. This distinction matters when measuring coverage. Comparing a width with the protected reference changes both the amount of search and the subsequent decision procedure.

| Initial parents | Second probe | Two-start finalists | Maximum calls per finalist, both starts and retries |
|---:|---:|---:|---:|
| 2 | 2 | 2 | 3,751 |
| 6 | 4 | 3 | 2,279 |
| 12 | 6 | 4 | 1,502 |
| 24 | 8 | 4 | 1,170 |

These allocations assume a supported subset and a full pool. Each initial probe has 83 evaluations and each second probe 166. Repaired candidates and retries count against the same ceiling. Shared checkpoints are charged in each search that uses them. Unused calls stay unused. Sensitivity calculations, constructing the common pool and the post-lock assessment are recorded separately from the optimizer allowance. Elapsed seconds sum per-operation wall times, including reused receipts. They are machine-dependent and can exceed elapsed time with parallel workers.

| Parents | Solver calls | Of which on repairs | Of which retries | Separate sensitivity calls | Summed seconds | Qualified finalists / attempted |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 59,916 | 568 | 10,820 | 4,018 | 1,679 | 16/42 |
| 6 | 76,803 | 3,886 | 13,220 | 7,062 | 2,836 | 17/63 |
| 12 | 96,939 | 4,924 | 14,749 | 10,902 | 3,661 | 24/84 |
| 24 | 106,414 | 8,504 | 12,488 | 10,568 | 3,161 | 24/84 |

The allowance across the 21 supported decisions was 168,000 calls per width. Repair and retry columns overlap. The 25 shared pools took 172 seconds. All contained 24 distinct structures, 600 in total, with 356 distinct graphs when counted separately per subset. At width 24, 42 repaired candidates entered the first probe, nine reached the final fit, and five qualified and won. All five were on CSTR easy.

The current fitting subset determines all choices. When a parent lacks a required path, the search can use its first legal repair. The first reduction protects both original parents. The second can drop one. The ledger records survival reasons, graph diversity, agreement of independent optimizations and the measured admission checks. On each full fit we also finish the three discarded members of the six-parent pool with exactly the same final allowance. These additional fits measure screening losses and cannot alter selection.

The exhaustive control cost 19,614 extra solver calls and 1,231 seconds. It retained both eligible winners, on basins and CSTR easy, and missed no eligible full-fit candidate in these five small pools. Three pools had no eligible winner. This control cannot exclude screening losses at 12 or 24 parents. Relative to the original 42 finalists, the 24-parent search screened out 12 and lost agreement on six more. It never screened out a two-parent winner. Ten of the 11 winners remained eligible and the CSTR-hard case above lost agreement.

## What limited T2

Two complements in each T2 task lack a required comparison. Removing a control or the informative administration schedule removes the evidence for the response. The four affected subsets account for 16 omitted events across T2-easy and T2-hard. The screen spent zero solver calls on them. Widening a roster cannot supply missing measurements.

The other two complements per T2 task had the required input evidence. Each produced 13 finalist fits across the four widths. All 52 fits were routed to numerical recovery. These counts include repeated equations under different budgets. They are neither independent samples nor counts of unique structures.

| Omitted-event fitting subsets only | Finalist fits | Hit a stage cap | At least one start lacked a pooled replay | Every pooled call failed for a start |
|---|---:|---:|---:|---:|
| T2-easy | 26 | 25 | 13 | 7 |
| T2-hard | 26 | 26 | 3 | 0 |

Symptoms overlap. For each finalist, read the retained fit after any retry. A cap means a recorded budget stop in at least one pooled or protected solve. A start lacks a replay if none of its numerical resolutions produced a verified pooled trajectory. In the last column every pooled residual evaluation for at least one such start returned the arithmetic-failure penalty. Extra iterations alone need not help an optimizer in that situation.

For example, in T2-easy fold 1, width two, parent `p02` achieved training NMSE 0.01218 at a checkpoint. Start zero exhausted 938 pooled calls. Start one hit the arithmetic penalty 30 times in 30 calls, then reported a small gradient. A constant penalty can have a zero numerical slope even when no usable trajectory exists. The retry did not restore the second start. The withheld decision is appropriate despite the low checkpoint error.

The only T2 exception to budget exhaustion also illustrates why agreement checks include safeguards. In T2-easy fold 0, width six, `p03` reached 0.02911763 from both pooled starts. Both protected solves terminated with matching errors near 0.02964543, but replay violated the insulin and disposal limits on `train_002`. Neither endpoint qualified.

## Assessment

The training process verifies the public prompt, event identities, fitting data and historical proposals. It seals all 25 choices across all widths before the independent scorer can run. The scorer rechecks the probe starts, survivor rules, effort, admissibility and identity of the exported fits. Each omitted event supplies only the permitted initialization and input schedule to prediction. The targets enter scoring afterwards. The full-data fit contributes to readiness and pathway review only.

Each forecast receives equally weighted, post-initial NMSE using the training scales of its fitting subset. An abstention counts against coverage. Error comparisons use common events within the same task. If the event sets differ, the report retains the paired changes but withholds a no-regression conclusion. If both sides abstain completely there is no evidence about prediction error. For equal nonempty coverage the [previous criteria](PHASE_C_MATCHED_REVISIONS.md) check pathway review, mean error, worst event, each output and missed extrema. The experiment has no promotion step.

An auxiliary audit applies existing warning checks to unrepaired finalists when no strict winner exists. Actual warning admission also depends on the outcome of a later revision round. The audit issues no forecasts and its results never enter the scores. All figures concern previously studied development folds. Official validation and test remain closed.

The protected reference reproduced its 42 forecasts and mean issued NMSE of 0.013651428. All breadth runs passed the ledger checks. After a full resume, the training lock, assessment and cost ledgers were byte-identical. The [revision resampling experiment](PHASE_C_REVISION_STABILITY.md) has a separate budget. The [graph analysis](PHASE_C_REVISION_PATHS.md) describes the decisions after the fact and cannot change the experiment.

**Next controlled experiment.** Reserve enough work to finish the existing parents first. Compare adaptive reuse of unspent stage calls with fixed allocations, including a feasible-start recovery when residuals are uniformly invalid. Count all work. Preserve response repairs, warnings, independent replay and downstream checks in both arms. A test of extra equations should use only the remaining allowance. No rule change follows from these inspected folds alone.

## Reproduce or resume

Use the same source checkout and sealed protected rehearsal, including its sibling `joint` directory. Run from the project root. The training plan begins with `9c944dd3f2ac`. Changes to the pinned implementation, source or plan require a fresh output directory.

```bash
set -e
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pr=output/protected-rehearsal-20261217/rehearsal
br=output/orion-breadth-20261218
.venv/bin/python -m scripts.breadth_panel --source "$pr" --root "$br/search" --workers 8
.venv/bin/python -m scripts.assess_breadth_panel --source "$pr" --root "$br/search" --out "$br/scores"
.venv/bin/python -m scripts.report_breadth_panel --root "$br/search" --scores "$br/scores"
```

The [lock](../output/orion-breadth-20261218/search/locked.json) identifies every subset summary. Read `search/<task>/<subset>/summary.json` for each stage, including the original and repaired identities, and `scores/<task>/<subset>/<arm>.json` for the corresponding review and omitted-event rows. Candidate IDs are local to a subset and search. Use the recorded hashes to match a prior proposal.
