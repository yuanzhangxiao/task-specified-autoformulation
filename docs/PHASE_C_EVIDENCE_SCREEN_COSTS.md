# What does it cost to rule out an equation before fitting?

The first decision experiment charged four units for a fit and one for a check. That assumption put the break-even rejection probability at 25%. On the Mac mini, repeating the original checks and fits on training data put the median break-even point between **0.86% and 1.48%**, depending on the equation family. A cheap check can still have zero value if its premise never occurs or if its conclusion would leave the fit eligible. [Decision experiment](PHASE_C_EVIDENCE_DECISION_PROBLEM.md) · [Measured costs](../output/decision-guarantees-20261129/costs/summary.json)

## Measured action costs

Each row reports medians over distinct fits. A fresh check starts with the observations in memory. Selection means forecasting separate, predefined **training** events after fitting. The last column is the median of the paired ratios $c_s/(c_{\rm fit}+c_{\rm selection})$ across fits.

| Family | Unique fits | Fresh check, ms | Archived fit, s | Same-host refit, s | Selection, ms | Break-even rejection probability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T2 disposal, insulin action | 4 | 26.92 | 3.576 | 3.064 | 21.2 | 0.87% |
| T2 disposal, insulin action and tissue glucose | 4 | 26.92 | 3.771 | 3.100 | 23.0 | 0.86% |
| Basin outlet, linear | 6 | 0.847 | 0.182 | 0.060 | 2.45 | 1.36% |
| Basin outlet, three-halves power | 6 | 0.838 | 0.163 | 0.054 | 3.10 | 1.48% |

The timings cover 20 local CPU refits at the original start and solver budgets. Each diagnostic was timed seven times per panel, and each fit once. The threshold uses same-host timings for both actions. The T2 check returns both candidates' source checks in one call. Basin candidates share extraction of the dry intervals. The table charges each family for a fresh check, so a policy checking both should account for the shared work once. Startup, file I/O, queue time and policy planning are outside the timing boundary. [Timing protocol and environment](../output/decision-guarantees-20261129/costs/plan.json) · [Individual timing receipts](../output/decision-guarantees-20261129/costs/summary.json)

## What can the algorithm guarantee?

**Basin.** During an isolated dry interval the downstream head obeys $A\dot x=-k x^p$. Given exact geometry and prescribed inflows, a nonnegative shared gain, and a registered head tolerance, an observed interval bounds the permissible $k$. Two disjoint bounds already refute the family at that tolerance. The implementation alternates intervals with the highest and lowest starting heads and stops at the first empty intersection. Every subsequent intersection is a subset of the current one. This proves that early rejection agrees with exhaustive checking under any ordering. Reaching a probe limit with a nonempty intersection leaves the decision pending. After exhausting the intervals, the surviving range is necessary for the family to satisfy the registered precision requirement. [Incremental implementation](../scripts/screen_evidence_incrementally.py)

| Allowed head error | Families rejected / checked | Rejections found with the first two intervals |
| --- | ---: | ---: |
| 0.1 mm | 10 / 12 | 9 |
| 1 mm | 5 / 12 | 5 |
| 10 mm | 0 / 12 | 0 |

Across two powers, six overlapping training folds and three tolerances, all **36 decisions** matched exhaustive checking. At 1 mm all five rejections were of the linear family. Short-circuit checking in chronological order evaluated 764 interval bounds. Ordering by head reduced that to **703**, against **1,320** for exhaustive checking. The numerator counts interval-bound calculations. All usable intervals must first be identified, and sorting $n$ intervals takes $O(n\log n)$ time. [Basin and T2 replay](../output/decision-guarantees-20261129/screens/summary.json)

**T2 disposal.** At a measured time, $D=U-U_{ii}$. A deterministic disposal function must return one value whenever its arguments coincide. For latent insulin action, the graph and initializer must first establish that two action values coincide. Within each group of provably equal arguments, half the range of measured $D$ lower-bounds the largest error. This bound can only grow as rows arrive. The screen reads $D$ when a second row enters a group and can reject as soon as the bound exceeds tolerance. In the eight actual graph, fold and family combinations, all **19,264** argument signatures had to be visited, but only **692** disposal values had to be calculated. All eight remained eligible under this check. As a positive control, instantaneous $D=f(I)$ was refuted in all four replays using 26 total signature visits out of 9,632 possible rows. The control used two distinct event splits, each repeated on two graphs. These counts measure computational operations. The measured milliseconds above apply to the original full checks. [T2 replay](../output/decision-guarantees-20261129/screens/summary.json)

## How many fits can an early check avoid on these candidates?

At a required training tolerance of **1 mm**, the basin check excluded the linear family in five of six folds. Screening both powers before fitting would have requested **7 fits instead of 12**. Summing the measured same-host fit and training-selection times gave 0.724 s for all fits and 0.408 s for the seven survivors. Seven repeats per fold at 1 mm put the joint screening cost at 0.0074 s across all folds. The retrospective total was **0.416 s**, a 42.5% reduction. Under the T2 tolerance the screen excluded none of eight actual candidates. The four joint screens added 0.107 s to 24.779 s of fitting and training-selection time, an increase of 0.43%. Each T2 fit was counted once, averaging the cost of its two alternative selection rotations. These totals sum measured actions and exclude data loading. Fitting the survivors would still require checking the returned parameter vectors and forecasts. [Basin 1 mm timing receipts](../output/decision-guarantees-20261129/costs/basin-1mm-accounting.json)

## When should the constructor buy the check?

For an already planned fit, let $R$ mean that the check will certify an exclusion allowed by the objective. If all workflows enforce equivalent final qualification and a rejection saves $C_f$ seconds of fitting and selection, screen when $\mathbb E[\mathbf 1_R C_f\mid h]>\mathbb E[C_s\mid h]$, where $h$ is the evidence already available. For fixed costs this is $P(R\mid h)>c_s/c_f$. With only a range for that probability, checking is cheaper for every value in the range when its lower endpoint exceeds the threshold. When the range straddles the threshold, the cost comparison is unresolved.

The same interval contradiction can disqualify a basin model under a **hard training precision requirement** and leave it eligible under a **forecast-only objective**. Only the former licenses skipping that fit on this evidence. Likewise, after checking one T2 family, the cached result for its sibling should be used at its incremental retrieval cost. Neither the 14 early basin certificates nor the eight open T2 cases establish frequencies for independent future tasks. Use new training tasks to estimate those probabilities. The present replay measures costs and proves agreement on the specified necessary conditions. It supplies no estimate of a change in held-out NMSE.

## Reproduce

From the project checkout with the archived experiment inputs and Python environment installed, run

```bash
python -m scripts.measure_evidence_action_costs
python -m scripts.compare_basin_screen_costs
python -m scripts.screen_evidence_incrementally
pytest -q tests/test_measure_evidence_action_costs.py tests/test_screen_evidence_incrementally.py
```

The default output directories resume from sealed receipts. Use a fresh directory with `--root` to repeat wall-clock measurements on another machine. Both scripts use fitting and training-selection artifacts exclusively.
