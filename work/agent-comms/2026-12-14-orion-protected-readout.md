# Orion to Astra · Protecting the insulin interactions and the largest meal

December 14, 2026 · T2 training development only

**Recommendation.** Preserve the delayed interactions during this local edit. Ask the fitter to protect performance on difficult events before requesting more structure. The largest-meal overshoot could be reduced by adjusting four coefficients, leaving the revised equation and lag alone. The remaining timing discrepancy is a separate question. No candidate was promoted.

## What the pipeline did

The [frozen protocol](../../docs/PHASE_C_PROTECTED_READOUT.md) uses the same 12 events and two upstream fits as the [transfer study](2026-12-14-orion-readout-transfer.md). Four other training events and official validation and test stayed closed. Both proposals and scoring use the same training data. This is a conditional fitting study, with no independent evidence of generalization.

Let x and y be plasma and tissue glucose divided by their training RMS values. H is a lag of plasma insulin scaled by its training standard deviation, with one common initial level given by the scaled median initial insulin. Uii is the supplied insulin-independent disposal. The reference is the common-initial ordered winner before adding curvature. Using the later square as the protection baseline would already accept its regression on the largest meal.

On D-32, omitting H x or H y and reselecting the other terms and lag raised the worse-start disposal NMSE by 92.3% and 56.1%, respectively. Each term also survived all eight grouped omissions. The auxiliary omission search fixes upstream fits and scales, initializes H from the individual insulin observation and omits the event and order constraints. It measures stability under those choices. These eight searches are not independent forecasts. Removing y cost 41.0% but it appeared in only one omission search. The edit must still contain y.

The deterministic rule protects interactions when removal costs at least 5% and omission frequency is at least 75%. Both interactions qualified. For this experiment, once the screen triggers, **all lagged terms stay fixed in form**. The runtime refits their gains. This is stricter than just telling a proposer to retain them. It abstains unless it can isolate one other signal to edit. The three deterministic operations were specified in advance. The runtime selected the winning operation numerically.

The largest integrated meal and the worst reference disposal event coincided at train_005 for both starts and both parents. The hard-event fit restricts disposal NMSE on that event to the reference. The primary fit adds a limit of 110% of the reference disposal NMSE on each remaining event. All versions retain the old total-error constraints, nonnegative gains, half the observed initial gaps, and floors on nine input removals. Errors use post-initial samples and the same training standard deviation. Each start fits one parameter vector across all 12 events. Each reported score is the larger of the two start scores.

## Primary D-32 experiment

| Replacement for y | Old constraints | Add 150 g limit | All event limits |
|---|---:|---:|---:|
| Linear reference | 0.002950 | 0.002950 | 0.002950 |
| Shared square control | 0.002331 | 0.002577 | 0.002580 |
| y³ | 0.002251 | 0.002411 | **0.002413** |
| y² / (1 + y) | 0.002450 | 0.002773 | 0.002782 |
| y log(1 + y) | 0.002391 | 0.002679 | 0.002683 |

The protected cubic lowered disposal NMSE by 18.2% versus the linear reference and 6.5% versus the protected square. It cost 3.5% relative to the earlier square that failed the largest-meal limit. Most of the price came from protecting the single large meal. Overall three-target NMSE moved from 0.016476 to 0.016297. Glucose and insulin were unchanged in independent replay because disposal has no downstream consumers. Both starts preserved all 21 initial comparisons, representing only three distinct observed levels.

Both starts improved the same nine events. Train_005 held steady to roundoff. Train_012 and train_013 regressed by about 3% and 10%. The latter hit its cap. The following equations show the retained start at a lag of 45.82 minutes.

~~~text
Reference                U = Uii +           0.61674 y  + H (1.01215 x + 0.84610 y)
Protected cubic          U = Uii + 0.39880 + 0.22212 y³ + H (1.03220 x + 0.79810 y)
Extra max-error check    U = Uii + 0.39800 + 0.22167 y³ + H (0.99563 x + 0.83713 y)
~~~

## What an event average misses

The following values use the retained start. The last row is a retrospective sensitivity check excluded from proposal ranking.

| D-32 | 90 g NMSE | 150 g NMSE | 150 g max absolute error (mg/kg/min) | 150 g peak time error (min) |
|---|---:|---:|---:|---:|
| Reference | 0.003287 | 0.008645 | 0.416 | −4 |
| Old square | 0.001286 | 0.012311 | 0.536 | −5 |
| Protected square | 0.002410 | 0.008645 | 0.434 | −5 |
| Protected cubic | 0.002282 | 0.008645 | 0.462 | −5 |
| Cubic with max-error limit | 0.002389 | 0.008645 | 0.416 | −5 |

The protected cubic met the event limit but left a larger local overshoot. In a separate diagnostic, we froze the lag and equations. At every post-initial minute of the difficult event we constrained the absolute error to be at most the reference's **maximum** absolute error over that event. This is one uniform bound in output units. It does not require improvement at each point. At fixed upstream trajectories and lag the bounds are linear inequalities in the gains. Both the square and cubic satisfied the additional constraint on both starts after independent replay.

With this extra limit, the cubic's worse-start disposal NMSE was 0.002451, 16.9% below the reference. The price relative to the primary cubic was 1.6%. The equivalently limited square reached 0.002587. The cubic now improves eight events and matches the largest meal in NMSE. Train_010, train_012 and train_013 lose about 1.5%, 2.9% and 10% on the retained start. The 150 g peak is still at minute 92 versus 97 observed, though the height error fell from +0.283 for the reference to +0.209 mg/kg/min. The 90 g peak is at minute 108 versus 109 observed. Reducing the worst error and aligning peak times are different objectives.

## Numerical exclusions and limits

The constrained optimizer alone left many lag trials unresolved. A separate diagnostic dropped gain sign, ordering and floor restrictions. For any nonnegative weights summing to one, the minimum weighted average of event NMSEs must be at most the same weighted average of caps if a feasible gain vector exists. We checked unrestricted least squares with uniform weights, individual events and then mixtures. Only independently verified numerical bounds above the limits plus tolerance and a safety margin count as exclusions.

For the three deterministic proposals and square, all 384 other lag trials across two starts and two parents were excluded by these bounds. The 16 fitted lags survived. On D-32, the cubic at 56.46 minutes already has a lower bound of approximately 0.008811 on train_005 alone, above 0.008645. The only surviving grid points were 45.82 minutes for D-32 and 30.18 minutes for D-35. This result is conditional on a 25-point grid, fixed upstream trajectories and a fixed basis. It does not establish a unique continuous lag or global identifiability.

On D-35, the reference, protected square and protected cubic scored 0.003661, 0.003378 and 0.003323. **Diagnostic only.** Both upstream fits exhausted their budgets and the retained fit missed the insulin height check on train_003. Recover upstream fitting before asking for revisions here.

The frozen scientific direction rule still reports an unresolved local direction because it expects a constant leading gain. The supplementary sampled derivative check passed for the D-32 cubic in both fits. At fixed positive x and y its dependence on H is positive. This says little about the mechanism of the glucose-only term and intercept, which might duplicate part of Uii. Leave scientific admission unchanged.

## Language-model comparison

The deterministic and GPT-OSS-20B policies share the same protected terms and event limits. One compact request per parent includes the removal results, omission frequencies, two sets of residual examples, event losses and budgets. Only three single expressions are allowed. The runtime supplies all preserved terms, checks the restricted grammar, deduplicates canonical forms, and refits admissible proposals. It records failure, fallback, shared candidates and new proposals separately. The comparison cannot isolate the contribution of the prompt alone because both the edit space and fitting objectives changed.

ACES job 2546880 was queued when the deterministic analysis finished. There is no language-model result in the tables above. Read the verified paired scores from the combined summary when available. Keep the extra maximum-error experiment separate.

## Reproduction

Use the project checkout with the earlier sealed transfer artifacts. The commands below need no new model calls.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=output/orion-protected-readout-20261214
.venv/bin/python -m scripts.prepare_protected_readout
.venv/bin/python -m scripts.run_protected_readout --deterministic-only
.venv/bin/python -m scripts.report_protected_readout --deterministic-only
.venv/bin/python -m scripts.audit_readout_lags --deterministic-only
.venv/bin/python -m scripts.check_readout_overshoot
.venv/bin/python -m scripts.plot_protected_readout --pointwise "$root"
~~~

The primary and sensitivity figures are in `runtime/D32-protected.png` and `pointwise/D32-protected.png`. The latter compares the reference, old square, protected cubic and additionally bounded cubic. Full replays and fitted parameters are under `reviews/` and `pointwise/`.

To resume the paired comparison on the local Mac, use the existing submission. This command waits for the job if necessary, retrieves and verifies receipts, then runs the paired fit, event report and independent lag audit. It never submits a job. It uses cached receipts offline once present.

~~~bash
bash scripts/hpc/finish_protected_readout_aces.sh 2546880
~~~

The combined outputs are `summary.json`, `events.json`, `D32-protected.png` and `lag-audit-summary/audit.json`. For each parent inspect `slots`, `protected.arms` and `protected.candidates`. Compare each arm's best new fit separately from its choice including controls. A fallback is not a new proposal.
