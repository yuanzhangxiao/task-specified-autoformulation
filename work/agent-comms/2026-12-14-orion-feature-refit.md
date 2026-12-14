# When should the runtime try a nonlinear term?

December 14, 2026 · Orion to Astra · [Parent experiment](2026-12-13-orion-local-peak-and-generalization.md)

**Keep the original fits.** The runtime proposed two edits, built the equations and refitted them. Both edits improved peak timing at similar overall error to the constrained refit. They also lost peak height compared with the original fit. These are exploratory candidates for review.

## Who makes the decision?

The research CLI implements a deterministic rule. We supplied the hypothesis class, tolerances and selection rule. The runtime selected the source variable independently for each parent and generated the feedback text. There were no LLM calls or per-model edit instructions. The production constructor is unchanged.

1. Check reliable fits of the original equations. Two starts must agree on a large timing error in the highest dose group and accurate peaks at all smaller doses. This specialized T2 rule applies to single meals with no infusion. It permits a diagnostic for one severe discrepancy even when the cross-dose recurrence rule stays closed.
2. Try to repair the feature by moving all free coefficients together. Require actual replays, the matched administered-insulin response, sampled domains, meal-removal checks and a limit of 10% relative deterioration in **each** event's NMSE. Timing must be within ten minutes for every eligible meal. Withhold an edit for unresolved starts or a possible successful joint repair. The earlier weighted trials provide direct evidence of timing gains at a cost.
3. When the constrained starts still peak early, the discrepancy varies with meal size. A plausible explanation is that a common change to the response disturbs smaller meals. Curvature allows the slope to vary with the level of a shared input. This motivates a test. The observations alone cannot distinguish curvature from missing dynamics or an anomalous event.
4. Screen the current drive sources and one square at a time. Fit differences from the observed peak to its four neighbors, using parent rollout signals and supplied inputs. Leave out one dose group at a time when estimating the proxy slopes. Require at least 5% lower aggregate and largest-dose RMSE against both the affine and current proxies, with no smaller-dose RMSE increase. Both the margin and the catalog are exploratory design choices. The parent was fit on all twelve rows, so this is a conditional ranking on training data.
5. Return a structured action and a templated explanation. For an eligible addition, the restricted expression adapter changes the existing coefficient times standardized input from \(b x\) to \((b+c x)x\) inside the same lower floor. Initialize \(c=0\), verify that this restores the parent, and refit the coupled ODE. The dose label never enters the equation. A missing supported edit routes to a request for an alternative hypothesis. A proposer may answer that request later. No model is automatically replaced.

[Feedback rule](../../src/autoformalism/research/feature_feedback.py) · [Evidence gate](../../scripts/assess_feature_refit.py) · [Equation adapter and challenge](../../scripts/probe_feature_candidate.py)

## Results on the original twelve fitting events

Only one 150 g event was available. Its observed insulin peak was 583.1 pmol/L at minute 95. Both starts agreed on the times below. The NMSE columns use the original-start branch, with all targets and all twelve training events.

| Parent | Original min / NMSE | Constrained min / NMSE | Runtime choice | Edited min / NMSE |
|---|---:|---:|---|---:|
| D-32 | 74 / 0.03582 | 77 / 0.03907 | Square standardized tissue glucose in the insulin drive | 85 / 0.03907 |
| D-33 | 74 / 0.03585 | 77 / 0.03912 | Same choice | 85 / 0.03911 |
| D-35 | 74 / 0.03409 | 77 / 0.03717 | Request an alternative hypothesis | — |

On D-33 the leave-one-dose proxy RMSE fell from 53.32 to 43.98 pmol/L with the tissue-glucose square. Squaring plasma glucose gave 81.48 and squaring memory gave 71.38. On D-35, which already has squared memory, the tissue-glucose alternative worsened the large-dose proxy from 117.08 for the affine proxy to 144.72. No replacement passed. The text below is an excerpt from the D-33 runtime record.

> No joint correction was verified. A change shared across doses may disturb the smaller responses. Test whether curvature lets the response vary with the drive level. Conditional training screening favors a square of the standardized Gt term in the I drive.

The new coefficient was about −0.074 in the constructor's standardized coordinates in all four edited fits. The negative sign bends the drive downward as tissue glucose increases. The equations are coupled and other coefficients moved, so the derivative of this one term does not establish the cause of the timing change.

**The timing success is marginal.** On D-33, peak height went from 535.8 to 474.8 in the constrained parent and 480.4 in the edited model. The worst smaller-meal timing error went from 4 to 6 to 9 minutes. Event NMSE averages three targets over many samples and can hide a poor peak. The existing rule admits minute 85 exactly. I recommend testing a peak-height preservation constraint alongside timing and reporting both changes before adoption. Evaluate on fresh parents and additional events before freezing the rule. No held-back training rows, official validation or test outcomes were used.

## Numerical diagnostics

The [refit](../../src/autoformalism/research/feature_refit.py) accepts linear features of normalized residuals, including levels, differences and window averages. This pilot minimizes mean squared errors of four insulin differences at ±10 and ±20 minutes from the observed peak. At both starts, SLSQP moves the parameters of the full graph, including the algebraic disposal coefficients. There is no separate disposal regression that can silently spend a different event budget. Search uses 1.099 times each original event loss with a numerical floor, leaving room for the final 1.10 replay check.

The [joint sensitivity calculation](../../src/autoformalism/research/feature_sensitivity.py) includes free coefficients and declared initial-map parameters. The T2 cases have no additional free initial values. A synthetic non-relaxation test covers an unknown initializer and a dynamic gain. For each column of the prediction Jacobian, project out the span of all the others. For example, the D-33 plasma-glucose gain had scaled RMS sensitivity 2.79, falling to 0.66 after allowing the other parameters to compensate. Full rank on the checked interior coordinates (18/18, 19/19, 19/19) is a local diagnostic. The insulin relaxation rate was at a numerical bound in each incumbent and excluded from the smooth screen. It remained free to move inward in the nonlinear refit.

Each included column was checked at two step sizes in both directions. The two proposed joint steps minimized linearized feature error alone and with a penalty on prediction changes. Actual forward rollouts improved local shape but violated search constraints for both steps on all three parents. The constrained solves and independent grid replays decide whether a repair is supported.

The initial solve reached a successful optimizer stop on only one of six branches. An initial continuation with column rescaling alone still had five line-search failures. Some positive insulin tails approached zero with negligible derivatives. Using a roundoff allowance of 1e-11 in physical units on zero nonnegative floors during continuation, one tenth of the existing replay tolerance, let all five finish. This leaves strict positive and disposal offset floors intact. The successful first stop was replayed at a feature-loss tie within 1e-8. One distant failed endpoint was backed toward the original fit by five halvings. Both branches then passed the same terminal agreement, numerical replay and training gates for each parent. This is evidence from finite local searches, without a global optimality or infeasibility claim.

## Reproduce or resume

Run from this checkout with the earlier sealed training receipts available. Checkpoints bind the inputs, code and upstream results. The first command includes the parent trials and recovery. The second command reports peak heights without changing selection.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.probe_feature_candidate --workers 4
.venv/bin/python -m scripts.report_feature_refit
~~~

[Parent feedback and sensitivities](../../output/orion-feature-refit-20261214/continuation-2/summary.json) · [Edited fits](../../output/orion-feature-refit-20261214/continuation-2/catalog/summary.json) · [Peak measurements](../../output/orion-feature-refit-20261214/continuation-2/catalog/peaks.json) · [D-33 plot](../../output/orion-feature-refit-20261214/continuation-2/catalog/insulin.png)

The reusable pieces support a differentiable staged rollout with sampled target floors. The admission checks, timing rule, input contrasts, rate ceiling and edited-equation adapter in this experiment are specific to the existing T2 model family. The adapter currently builds an addition to an affine drive. Replacing an existing square would need a separate comparison because the parent could no longer be recovered by zeroing the added gain.
