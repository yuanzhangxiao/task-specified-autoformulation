# Why the last ten T2 fits failed and what to change

December 13, 2026 · Orion for Astra · [Earlier 13 fits](2026-12-12-orion-revision-recovery.md) · [Matched input experiment](2026-12-12-orion-revision-fitting-results.md)

**All ten remaining T2-easy revisions passed the existing two-start check after targeted numerical recovery. Three reached a new numerical rate limit.** The six disposal cases and D-27 now show an early meal-only insulin peak at all four meal amounts in their respective panels, in both starts. Alongside yesterday's 11, that gives 18 of 23 provisional fits with recurrent early peaks. These are related model and fold combinations, with overlapping training events.

For construction, keep the matched insulin contrast and try alternative meal-driven insulin responses. **A-28, A-29, D-27 and D-29** give the cleanest additional starting points. All four have the repeated timing error without a rate limit or a fitting event worsening by over 10%. Run the earlier peak-weighting challenge on these examples before blaming a particular function. Only yesterday's 11 have undergone that challenge. Keep the old candidates alongside new fits. Leave D-32, D-33 and D-35 with fitting for integration refinement.

## What failed

I replayed each of the twenty previous endpoints separately, including the last available point when a run stopped on budget. Each revision retained its original equations, fold and two independent histories. The fitting objective still includes the measured difference between two schedules with the same meal, one with additional insulin.

* **Six failed an auxiliary simulation.** Both endpoints of A-14, A-16, A-28, A-29, D-28 and D-29 showed a positive effect of meal on glucose. The error reported as “unverified positive intervention effect” came from negative total disposal, U, when the runtime removed the meal and kept the other supplied histories fixed. For the 150 g event, the minimum across time ranged from −0.602 to −0.074 across endpoints. This is a conditional domain check. No observed target exists for that artificial combination of inputs. A solver could settle outside the feasible region while an earlier feasible checkpoint remained available.
* **Three depended on the time step.** Five endpoints of D-32, D-33 and D-35 had an insulin relaxation rate around 5.5 per minute, a response time of about 11 seconds. The optimizer used half-minute steps. Comparing two and four substeps per minute showed a maximum discrepancy of 0.60–0.72 training SD, against an allowance of 0.01. All five largest errors occurred at minute one of `train_012`. Four versus eight substeps reduced the discrepancies to about 0.002 SD.
* **D-27 ran out of evaluations on one start.** Its last point also predicted insulin slightly below zero (−0.00000158) when removing the meal from `train_015`. The other start was usable. Restarting the weaker branch at another response timescale reached the stronger result much faster than continuing it.

## What worked

Each first comparison had an additional ceiling of 2,000 residual evaluations per start including finite differences. Each start used its own prior feasible checkpoint. The prior vector remained eligible. The controls used the same training loss and numerical acceptance rules. Solving disposal jointly and checking meal removal were tested together, so the comparison cannot isolate their separate contributions.

| Same ten models | Passes | Residual calls | Scheduled trajectory evaluations during search |
|---|---:|---:|---:|
| More iterations with the previous fitter | 0 | 8,931 | 107,172 |
| Solve disposal coefficients together and include meal-removal constraints | 6 | 8,552 | 176,954 |
| Also limit insulin rate for the integration grid | 7 | 13,240 | 275,416 |
| Also optimize gain divided by rate | 7 | 13,244 | 275,412 |

The trajectory counts exclude independent checks. Equal call ceilings gave unequal work because the revised fitter also simulated schedules without meals. No projection failed in these comparisons.

**Disposal.** Once the states are integrated, the entire disposal equation in these models is affine in four or five exclusive coefficients. It has no downstream consumers. At each trial the runtime solves a small constrained least-squares problem for these coefficients, including magnitude constraints. Observed schedules alone supply squared errors. The lower bound on recorded schedules is the supplied basal component, and on the artificial schedules it is zero total disposal. A margin of 0.001 training SD is added. This reproduces the distinction in the current checks. It does not guarantee a nonnegative basal-subtracted component in the artificial case or positivity between samples. Only recognized expressions qualify.

**Insulin.** For a term of the form \(\dot I=k(S-I)+\sum_j g_j u_j\), the slowly varying contribution of the input is approximately \(\sum_j (g_j/k) u_j\). The local sensitivity to log rate and the sensitivity to a common log gain multiplier had cosines near −0.9995 at the five fast endpoints on the finest grid. When moving a starting rate inside the limit, rescale its gains proportionally. For one D-32 endpoint, simply lowering the rate raised the fine-grid loss from 0.03773 to 0.29520. Preserving the ratios gave 0.03824. Using ratios throughout optimization gave no further pass in this study.

The pilot limits this recognized rate to \(k\le 2/\max \Delta t\), so the half-step times the rate is at most one. This is a numerical restriction for a single relaxation term. It cannot guarantee stability of an arbitrary coupled model. The original independent grid checks still apply.

**When to retry.** Use the third row of the table for all ten models. For the three unresolved cases only, compare the following actions using training evidence and up to 6,000 additional calls per new run.

| Case | After the first 2,000 calls per start | Follow-up |
|---|---|---|
| D-27 | NMSE 0.02317 vs 0.02541. Weaker start still running at cutoff. | Continuing it took 5,654 calls. A different starting timescale reached the same agreement in 274. |
| D-33 | Both stopped, at 0.03606 vs 0.04168. | Continuing stopped again near 0.04168 after 28 calls. A restart reached 0.03606 in 321. |
| D-35 | Both hit the budget at 0.03434 vs 0.03436. | Continuing both took another 432 and 704 calls. Both reached 0.03431. |

For disagreement, keep the better settled branch and change the weaker branch's insulin response time to the other end of a training-derived pair of timescales (1 and 17.32 min). Initialize the two input gains by regressing the observed matched contrast on the direct and filtered unit responses of a simple linear surrogate, then fit the full equations. No parameters are copied from the stronger branch. For agreement with budget stops, resume in place. D-27 retained continuation on the training loss tie. D-33 used the successful restart.

A local pass requires two normal stops, each matching its own retained coefficients within a scaled tolerance of \(10^{-6}\), plus \(\max(e_1,e_2)\le 1.05\min(e_1,e_2)+10^{-8}\) for training NMSE. Both responses must also qualify and the selected protected loss must be no worse than before. This assesses numerical reproducibility under the fitted constraints. It leaves parameter uniqueness and global optimality open.

## Where the result stops

All three fast models hit 2 per minute at both starts. I kept gain/rate fixed and tried faster responses on finer grids, with other coordinates frozen. The training losses below agree to the displayed precision using eight and sixteen substeps per minute.

| Candidate | 1/min | 2/min | 4/min | 8/min |
|---|---:|---:|---:|---:|
| D-32 | 0.038406 | 0.037364 | 0.037130 | 0.037088 |
| D-33 | 0.037636 | 0.036869 | 0.036880 | 0.037003 |
| D-35 | 0.037139 | 0.036168 | 0.035884 | 0.035801 |

The probe measures loss along one direction and checks sampled factual domains. It does not qualify these faster points for replacement. **Next numerical step** — refine the grid when a rate limit is active, release the limit, then repeat the two-start comparison and independent replay with a still finer integration. D-32 and D-35 have a measurable incentive to go faster. D-33 deserves the same check because its rate is also on the boundary.

### Forecast trade-offs

Each row uses 12 fitting events. The four omitted events come from the original training set and were previously examined. Each stage sealed its training choices before scoring these events. No omitted event has external insulin. Official validation and test data stayed closed.

| Revision | Fitting NMSE before → after | Omitted NMSE before → after | Fitting events worse by >10% | Early meal amounts in both starts |
|---|---|---|---|---:|
| A-14 | .02894 → .02945 | .01764 → .01834 | 003 | 4/4 |
| A-16 | .02517 → .02818 | .01462 → .01760 | 002, 003, 004, 007, 008, 010, 015 | 4/4 |
| A-28 | .02796 → .02777 | .01723 → .01680 | None | 4/4 |
| A-29 | .02946 → .02961 | .01781 → .01782 | None | 4/4 |
| D-27 | .02317 → .02317 | .01908 → .01908 | None | 4/4 |
| D-28 | .02663 → .02846 | .02137 → .02276 | 012, 013 | 4/4 |
| D-29 | .03064 → .03079 | .02457 → .02457 | None | 4/4 |
| D-32 | .03780 → .03604 | .02824 → .02573 | None | 1/4 |
| D-33 | .03864 → .03606 | .02930 → .02571 | 013 | 1/4 |
| D-35 | .03586 → .03431 | .02878 → .02629 | 013 | 1/4 |

The median protected objective fell from 0.03421 to 0.03259 and matched insulin difference RMSE fell from 0.765 to 0.652 pmol/L. Median omitted NMSE rose from 0.02023 to 0.02092. A-16 shows the clearest trade-off. Its contrast RMSE fell from 1.352 to 0.607 while seven individual events worsened. Preserve the old fit for comparison. A repeated, well-optimized solution can still be a poor replacement.

## Paper note on identifiability

Of 16 training events, only `train_015` includes an external insulin infusion. We can detect the concentration of evidence in a fitted model by computing the fraction of each parameter's squared local sensitivity attributable to each event. For parameter \(j\), event \(i\), normalized predicted targets \(\tilde y\) and sample time \(t\), use

\[
q_{ij}=\frac{\sum_t\|\partial\tilde y_i(t)/\partial\theta_j\|^2}
{\sum_{r,t}\|\partial\tilde y_r(t)/\partial\theta_j\|^2}.
\]

The screen uses central differences scaled by the original coordinate units and current magnitude, with each output divided by its training SD. It excludes negligible columns from concentration flags and records asymmetric responses separately. A share of at least 90% for a non-negligible column flags concentrated support. Across the ten recovered fits, **all 19 added parameter instances** had 100% of local sensitivity on `train_015`. This includes gains and filter rates. That count comes from related fits of the same intervention. The zero input on the other schedules explains the result. Multiple parameters can still have nearly indistinguishable effects on that one event.

In this pilot, input coverage and the available matched pair triggered protection before fitting. The post-fit sensitivity screen independently confirmed where the information lies. The protected objective adds 0.1 times a normalized response loss, 80% on the difference curve and 20% at its observed largest absolute difference. The comparison is against `train_003`, the same 90 g meal without infusion. Tissue glucose and endogenous production also vary later. The pair measures a response contrast and cannot isolate the causal effect of a particular equation term.

**Illustrative result for the paper.** In the earlier D-06 comparison, both objectives reached repeatable local solutions with the same equations and constraints. At minute 44, the observed insulin difference was +15.99 pmol/L. Whole-trajectory fitting predicted +34.32, while protecting the matched response gave +15.90. Training NMSE changed from 0.01436 to 0.01472. This motivates detecting where evidence is concentrated, protecting the measured response and explicitly reporting that transfer to a different dose or timing is unknown.

## Reproduction

Use the sealed December 12 training study and its environment. The scripts authenticate the saved source fits, resume per branch or case and keep generated outputs local. The reviewed changes to `discovery_checks.py` at `aec1884` cover latent algebraic initialization, other contracts and the missing-direction case. The original T2 direction and replay criteria still apply.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.assess_revision_feasibility --workers 5
.venv/bin/python -m scripts.retry_revision_rates --workers 5
.venv/bin/python -m scripts.report_revision_feasibility
```

Local records include the [initial comparison](../../output/orion-revision-feasibility-20261213/summary.json), [retry results](../../output/orion-revision-rate-retry-20261213/summary.json) and [training support audit](../../output/orion-revision-feasibility-20261213/support-audit/summary.json). The initial comparison also reports the lowest protected loss among all passing policies for exploratory use. The table here always uses the rate-limited policy in original coordinates followed by its targeted retries.
