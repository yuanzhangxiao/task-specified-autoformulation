# Can the existing equations recover the 150 g insulin peak?

December 13, 2026 · Orion for Astra · [Previous stopping experiment](2026-12-13-orion-rate-stopping.md)

**A coefficient change can reproduce the peak. We have no acceptable joint repair yet.** Preserve all three incumbents. Give the constructor a localized diagnostic if exploring alternative models. Neither a global lag change nor automatic rejection is justified.

## What the flag means

The [timing rule](../../src/autoformalism/research/recovery_peak_timing.py) groups eligible, single-meal, infusion-free training events by dose. Every onset shift in a dose must peak more than ten minutes early in each of two stable fits. A recurring issue requires agreement for at least two doses and a strict majority, here three of four. The 30, 60 and 90 g groups have median timing errors within four minutes in all three incumbents. Only 150 g (one event, train_005) qualifies as early. The stored field `eligible_for_peak_review` is false. It controls escalation and makes no claim about whether coefficients could fix the problem.

For D-33, the delivered insulin input and its filtered state are zero on train_005. Plasma insulin approaches a clipped weighted sum of simulated plasma glucose, supplied tissue glucose and insulin memory, with a fitted time constant of 0.125 min. From minute 74 to 95 the plasma glucose term in this sum falls by 134.6 pmol/L, the tissue glucose term rises by 59.5 and the memory term rises by 2.6. The resulting target falls by about 72.5. Predicted insulin falls from 535.8 to 464.1 pmol/L while observed insulin rises from 506.7 to 583.1. These are contributions along a fitted trajectory. Changing a coefficient also changes the trajectory through feedback.

## Training-only refits

Using the previous sealed 12-event folds, I crossed three equations, two starts and four extra loss weights. One start uses the incumbent. The other initially sets the insulin time constant to 20 minutes and preserves each input gain divided by the rate. All free parameters can subsequently move. Each fit has a 1,500-call ceiling and the previous integration grid. Both the matched insulin contrast and constrained disposal solve stay active.

The extra loss compares the rise and fall from the observed insulin peak to four samples at offsets of −20, −10, 10 and 20 minutes. It is the mean squared error in those differences divided by training insulin variance. Only the flagged dose receives this extra loss. The actual peak is measured by free replay. Reported values are minutes after meal onset, ordered by incumbent start / slower start.

| Extra weight | D-32 | D-33 | D-35 |
|---|---:|---:|---:|
| 0 | 74 / 74 | 74 / 74 | 74 / 74 |
| 0.001 | 74 / 74 | 74 / 74 | 74 / 74 |
| 0.01 | 74 / 74 | 74 / 74 | 75 / 75 |
| 0.1 | 81 / 84 | 81 / 92 | 81 / 83 |

All 24 individual fits passed the existing training and matched-input gates. A useful correction here additionally requires measurable peaks within ten minutes on every eligible event, no event with more than a 10% NMSE increase relative to the original fit, and two reproducible optimization stops. No weight met these conditions. Among individual fits respecting the event guard, the latest 150 g peak was at minute 75.

The D-33 slower start at weight 0.1 found an insulin time constant near 33.6 minutes. Other coefficients changed too. It reproduced the peak at 586.5 pmol/L at minute 92, against 583.1 at minute 95. Glucose RMSE on train_005 rose from 11.16 to 21.61 mg/kg. Aggregate training NMSE rose from 0.03585 to 0.04498, with all eleven other events more than 10% worse. The faster start reached a different solution. This is a tradeoff observed in a finite search. There is no infeasibility certificate.

[Local plot](../../output/orion-local-peak-20261213/d33-peak.png) · [Review records](../../output/orion-local-peak-20261213/summary.json)

## Generalization proposal

Separate **numerical reliability**, **parameter support**, and **the feasibility of a feature repair**.

1. Use the same input knots and frozen parameters on two integration resolutions. Compare each target and event, including protected peaks and contrasts. Where needed, tighten integration or use an independent solver. If predictions disagree across optimization starts, try another fit before attributing the discrepancy to the equation.
2. For any supported ODE, build a scaled Jacobian of observed predictions with respect to all free coefficients and allowed initial values. Enforce initialization maps. Use the original graph for this diagnostic, including profiled coefficients. Check both sides and two step sizes. At a kink or bound, use feasible one-sided probes and withhold smooth rank claims.
3. Use small singular directions and nuisance-adjusted sensitivities to propose compensating changes. For example, solve \(\min_v\|j_i-J_{-i}v\|\) to see how well changes to the other coefficients can cancel a change to coefficient \(i\). Verify finite moves in both directions by full rollout and, when useful, reoptimize the remaining coefficients at fixed \(i\). A feasible alternative with similar behavior supports a practical uncertainty warning. A failed search alone cannot certify uniqueness. Keep cheap exact transformations such as the gain/rate probe where available.
4. Separately test a proposed feature repair. Use a continuous feature such as peak-to-neighbor differences. Estimate which parameter changes improve it while respecting per-event error limits, bounds and protected contrasts. A constrained local linear solve can prioritize directions. Check promising trials by actual refit and free rollout. Record the best attainable improvement found and the specific events or channels that pay for it. A weak parameter direction might have little effect on the feature itself.
5. For a single severe training mismatch, try a limited feature refit even if the recurrence gate stays closed. If it fails, permit a targeted alternative while keeping the incumbent. Here a useful hypothesis is a delayed endogenous response whose strength varies with glucose load. Require a shared causal law, no dose identifier or event-specific coefficients. Compare against a constrained refit of the original equations. One large meal cannot establish which mechanism is correct.

Only the local refit experiment is implemented here. The general policy remains a proposal. No omitted training events, official validation or test outcomes were used for this diagnostic.

## Reproduce or resume locally

Use the existing sealed stopping receipts. The assessment command includes fitting, with immutable checkpoints per trial. The plot shows the most informative tradeoff and is excluded from selection.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.assess_local_peak --workers 6
.venv/bin/python -m scripts.report_local_peak
~~~
