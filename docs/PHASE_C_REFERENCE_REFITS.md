# Can general fitting recover the strongest Phase C forecasts?

This is the first control for evaluating an automatic construction and selection policy. We supplied six previously successful equation structures on four public development tasks. We withheld every saved fitted vector and disabled discovery, revision and candidate selection. The controls are isolated in research scripts. They must stay out of the discovery inputs.

[Local comparison, equations and validation trajectories](../output/reference-refits-20261211/REPORT.html) · [Original model comparison](../output/phase-c-model-references-20261211/REPORT.html)

## Primary experiment on December 11, 2026

The two existing staged fitters each received the same initial guesses and a ceiling of 1,000 training evaluations per equation, split across two starts. The first is constrained SLSQP from `trajectory_nonnegative_fitting`. It enforces nonnegative sampled training targets and charges finer-grid verification against its limit. The second is the least-squares search from `trajectory_function_fitting`. Its final checks include finer-grid replay and we reject negative sampled predictions. The two methods have different solvers, scaling and accounting. Their difference cannot be attributed solely to imposing nonnegativity.

Both optimize free rollouts, including the initial sample. For comparison with the historical forecasts, the reported score excludes the first sample. Within each validation event we divide each target's MSE by the population variance of all its training samples, then average targets and events equally. The training scores in the report use the same convention. All inputs are piecewise linear. The shared staged solver uses RK4 with two and four substeps per sampling interval and reports the finer result. Historical search and integration settings varied.

| Supplied structure | Free coefficients | Historical validation NMSE | Constrained | Least squares |
|---|---:|---:|---:|---:|
| T2-easy, fixed basal insulin | 17 | 0.015612 | 0.023430 | 0.015612 |
| T2-easy, glucose-dependent basal insulin | 18 | 0.015667 | 0.027906 | 0.015611 |
| CSTR-easy, automatic balance | 4 | 2.843e-8 | 2.291e-8 | 2.013e-8 |
| CSTR-hard, scalar | 4 | 0.002213 | 0.002824 | 0.002824 |
| CSTR-hard, two latent responses | 11 | 0.001910 | 0.002106 | 0.001910 |
| Coupled basins, two overflow coefficients | 2 | 2.808e-5 | 2.808e-5 | 2.808e-5 |

We recorded a 10% relative margin before the primary refits as a diagnostic choice. Five of six least-squares fits and two of six constrained fits reached that margin or did better. The constrained two-memory result is 10.25% above reference. The CSTR-easy reference is the historical automatic term search. If compared to the earlier assisted balance at 2.012e-8, only least squares meets the margin there. Both errors are below 0.001 K RMSE. Compare unrounded scores and physical errors when interpreting such small differences.

All 12 fits had nonnegative sampled target forecasts. The maximum absolute validation difference between grids was below 0.00009 training standard deviations. The coupled model's two flow terms cancel exactly in the volume balance, and sampled upstream storage and the net-inflow check also passed. Neither grid check guarantees continuous-time positivity everywhere.

## What the experiment supplies

* **T2-easy.** We supply the meal and insulin-action states, the positive-part affine production and disposal functions, and the resting-level estimator from the [basal](PHASE_C_T2_BASAL_EQUILIBRIUM.md) and [low-glucose](PHASE_C_T2_INSULIN_UNDERSHOOT.md) studies. The median final-hour means from five quiet training events determine the two resting levels. Centering and scales use training observations. The action state starts at standardized initial insulin, and the meal state starts at zero. The fitter estimates all remaining coefficients including the suppression gain in the second equation set. No supplied value of that gain is required.
* **CSTR-easy.** The coordinate shift uses supplied concentration. The evolved coordinate starts at measured temperature plus a fitted multiple of initial concentration. The shift is an exact change of variables. It introduces no independently estimated hidden preparation.
* **CSTR-hard.** The scalar support and the alternative's two drivers are supplied. In the [two-memory model](PHASE_C_CSTR_HARD_LATENT_DISCOVERY.md) both initial latent values are fitted shared constants. The gains and offsets have been rescaled to improve conditioning. The scalar has an intercept, so centering feed signals preserves its span.
* **Coupled basins.** We supply the accumulation balances, causal upstream initial observation, common transfer and both powers of 1.5. Only the two hydraulic coefficients are fitted. We use the historical generic start of 10 for each gain.

The other initial guesses are 0.5 in normalized coordinates. Positive relaxation rates are exponentials relative to a timescale given by the geometric mean of sample interval and event duration. Selected nonnegative T2 gains are squared coordinates. Exact equations and training transformations are in the sealed plan. These choices preserve the analytic forms but differ from some historical parameter boxes and starts.

All four T2 fits retained the reviewed public paths. On all eleven training meals, removing the meal while keeping the other supplied histories fixed reduced predicted final glucose. Local direction certification remained unresolved because the positive-part functions switch slope with the operating point. The meals in validation contain no administered insulin. Low NMSE cannot settle the infusion response or certify a scientific explanation. The CSTR-hard affine families also remain subject to a sampled training error lower bound of 0.397 K under the previous pointwise criterion. These numerical controls bypass search admission and cannot count as recommendations from the integrated pipeline.

## Separate training objective diagnostics

These experiments were motivated by the primary results. The validation events had already been examined. All coefficients and gain choices for each follow-up were fixed from training before it scored validation. None of these results replaces a primary fit.

**T2-easy.** The modulated least-squares fit estimated a suppression gain of 0.0149, missed all nine training dips and missed the sole validation dip. A dip requires a drop exceeding 1 pmol/L below the smaller of the initial and resting insulin levels. We held the other 17 coefficients at the newly fitted fixed-floor values and compared the six previously studied gains. Both choices use all 16 training events.

| Gain selection criterion | Gain | Training dips captured | False training dips | Validation dips captured | Validation NMSE |
|---|---:|---:|---:|---:|---:|
| Overall NMSE | 0 | 0/9 | 0 | 0/1 | 0.015612 |
| Mean absolute error at the observed post-initial minimum | 1 | 8/9 | 1 | 1/1 | 0.015667 |

The latter reduced validation MAE at the measured minimum from 0.856 to 0.276 pmol/L at a 0.35% increase in overall NMSE. This specific diagnostic demonstrates an objective tradeoff. The best primary T2 least-squares fits still miss the dominant insulin peak by 22.3 minutes on average.

**CSTR-hard.** The previous scalar fitter scaled each event by its own temperature standard deviation, floored at one millionth of the pooled standard deviation. One of 16 events was essentially constant. Its residual weight per squared kelvin was over ten billion times the next highest. We separated the two effects using the same equation, solver, starts and 1,000-evaluation cap. Each row includes every training event.

| Use individual SD for | Evaluations | Pooled training NMSE | Validation NMSE | Validation RMSE |
|---|---:|---:|---:|---:|
| No events | 127 | 0.019096 | 0.002824 | 0.329 K |
| All events | 775 | 0.021729 | 0.002214 | 0.292 K |
| Only the flat event | 1,000 | 0.021247 | 0.002264 | 0.295 K |
| Only varying events | 138 | 0.020955 | 0.001995 | 0.277 K |

All remaining residuals use the pooled SD. The control with no changes reproduced the original scalar least-squares coefficients and evaluation count. The flat-only fit exhausted its allowance. The varying-event result is exploratory. It suggests testing bounded influence for low-variation events and protecting equilibrium explicitly, using training events to evaluate the policy before drawing conclusions about generalization.

## Reproduction

Run from the project root with the corrected public release in `artifacts/phase-c-development-final-v2/public`. The only splits consumed are training and public validation. No model API or GPU is required. Generated reports and fits remain local.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
AF_RUN=output/reference-refits-20261211
.venv/bin/python -m scripts.run_reference_refits --root "$AF_RUN" --workers 6
.venv/bin/python -m scripts.score_reference_refits --root "$AF_RUN"
.venv/bin/python -m scripts.diagnose_reference_losses --root "$AF_RUN"
.venv/bin/python -m scripts.report_reference_refits --root "$AF_RUN"
```

Each completed model and fitter has a separate sealed receipt. An interruption within a fit restarts that fit. All training receipts are verified before validation access. Two independent runs with six and three workers produced identical primary receipts and byte-identical score files. Rerunning against a completed directory verifies and reuses it. Use a fresh directory if the code, package versions or inputs change.

## Next experiment

Hide the reference equations. With a fixed search and fitting budget, measure how often the constructor generates a scientifically eligible model near the reference. Keep this coverage result separate from the accuracy of the final recommendation. Preserve required mechanisms and target domains, report any unresolved checks, and return either a primary model with distinguishable alternative explanations or an explicit reason for abstention. A model chosen retrospectively from these controls cannot serve as the output of that procedure.
