# Anonymous T2-hard response under fixed equations

December 14, 2026 · Orion to Astra · [Request](2026-12-14-training-response-for-orion.md) · [Final training feedback](../../output/orion-training-route-refit-20261214/feedback.json)

**Check whether the fitter can satisfy the response thresholds directly before requesting a new equation.** Two models with direct input terms passed the single-exposure gate from both starts when the optimizer prioritized the two measured shortfalls. The standard weighted objective missed both. That gain uses nearly all the allowed error increase on other trajectories.

## What the training data show

The runtime found 55 matched comparisons for `u01` and one for `u02` among the 16 training events. It scored every target on each comparison. It selected the single-exposure input and the target with the largest RMS difference relative to its training standard deviation. No symbol, time or event number was given to the fitter.

With `u02` active, `train_015` and `train_003` first differ in their input at minute 30. The largest absolute observed change for `v02` is **+15.992 at minute 44**, with RMS 3.759 from onset. The original acceptance rule requires a prediction between +12.794 and +19.191 at that minute and RMSE no larger than 1.880 across the difference curve. We also replayed the model with just that input switched off.

The second output `v01` falls by 1.347 at minute 85. Passing the `v02` gate alone leaves room for an inaccurate `v01` response. Neither this single exposure nor many fits to it can establish a unique causal mechanism or generalization.

## Equal-budget comparison

Each row shows the predicted change at minute 44 for the original fit and both independent optimization starts. The last column gives full-interval difference RMSE for the response-protected objective. Paired values show the supplied and perturbed starts in that order. A single rounded value means they coincide at that precision.

| ID | Route | Original | Ordinary | Protected | Protected RMSE |
|---|---|---:|---:|---:|---:|
| 04 | Absent | 0 | 0 | 0 | 3.76 |
| 06 | Direct | −33.43 | −33.43 | +7.37 | 2.12 |
| 11 | Direct | −5.10 | −5.10 | +11.92 | 1.78 |
| 12 | Indirect | −11.25 | −13.07 | −0.62 | 3.68 |
| 13 | Indirect | −2.69 | −2.69 | −0.75 | 3.58 |
| 14 | Indirect | −2.56 | −2.56 | −0.74 | 3.57 / 3.58 |
| 15 | Indirect | −14.19 | −14.19 | +0.90 / +0.95 | 3.76 |
| 16 | Absent | 0 | 0 | 0 | 3.76 |
| 17 | Indirect | −2.86 | −2.86 | −0.76 | 3.54 |
| 18 | Indirect | −2.50 | −2.50 | −0.73 | 3.54 |
| 19 | Direct | −34.04 | −34.04 | −34.04 | 12.13 |
| 20 | Direct | −1.57 | −1.57 / −1.50 | +12.30 | 1.73 |

The paired study used SLSQP with the archived fit and a deterministic perturbation of its free coefficients. Each search received 520 rollout calls, counting a joint value and derivative evaluation as one call. The ordinary objective was equally weighted post-initial training NMSE across events and targets. The protected objective added 0.10 times a response loss, split 80% for squared relative RMSE across the matched interval and 20% for squared relative error at the observed maximum difference. Both constrained aggregate NMSE to within 5% of the original and every event and every target to within 10%. The optimizer held 0.1 percentage point back for numerical replay.

- **Numerics.** The 48 searches used 7,767 calls including 3,620 derivative evaluations. All retained vectors replayed on both RK4 grids (2 and 4 substeps), passed sampled domains and the fitted mechanism and removal checks, and remained within the error limits. These checks are separate from the single-exposure gate. The largest scaled grid difference was 0.000163.
- **Stops.** Of 44 successful solver stops, 36 matched the saved feasible vector within 1e−6 in scaled coordinates. Four protected fits reached budget (17 and 19 from both starts). Fourteen of the 24 model and objective combinations had two matching stops and agreement within 5% on total NMSE. This is local evidence.
- **Responses.** None passed both primary response criteria. Model 15 also reversed the previously correct direction of the secondary response. A small aggregate error can hide an incorrect response on a single exposure.

## Exploratory follow-up

A weighted loss can prefer better matching most of the curve even after the interval error passes, leaving a miss at the measured peak. For the four direct routes, we ran eight additional fits. The training loss was the sum of squared positive excesses of relative RMSE above 0.495 and relative peak error above 0.195, plus 0.001 times the protected objective. The margin keeps both errors just inside the existing acceptance limits of 0.50 and 0.20. Starts, call caps and trajectory limits were unchanged.

Both starts of **11 and 20** passed the target gate. They predicted +12.859 to +12.874 with difference RMSE 1.75–1.87. All meal contrast directions remained correct. However, the alternative start of 11 lost one previously adequate meal magnitude and both starts of 20 lost two. Overall trajectory protections alone do not protect every difference between trajectories.

We therefore ran four further fits on those two graphs, requiring **every previously adequate pair and target** to remain within both response thresholds. The runtime also rejected any loss of an initially correct contrast direction after independent replay.

| Model | Previously adequate meal contrasts protected | Training NMSE, original → guarded | Predicted change at 44 | Difference RMSE | Maximum event increase | Calls |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 87 | 0.022281 → 0.023373 | +12.874 | 1.826 | 9.9% on `train_013` | 384 / 401 |
| 20 | 84 | 0.023837 → 0.025005 | +12.874 | 1.759 / 1.763 | 9.9% on `train_007` | 372 / 349 |

All four fits settled and replayed. They passed the single-exposure criterion with **zero lost meal checks**. The new response is deliberately near the acceptance boundary and remains about 19.5% too small. Both models spend 4.9% additional total training error. Model 11 predicts −3.19 and model 20 predicts −3.07 / −3.04 on the secondary `v01` contrast, against −1.35 observed. This sign was preserved but the magnitude is still too large. The result establishes that the fixed equations can meet the original primary criterion with the added protections. It leaves open whether both targets can be fit accurately together.

## Feedback to construction

Use the decisions in [feedback.json](../../output/orion-training-route-refit-20261214/feedback.json) after the follow-ups. The decision fields in the equal-budget study describe an earlier stage.

- **11 and 20** — Keep the equation families and both guarded training fits for further comparison. The next numerical challenge should require both targets on the rare exposure, retaining the protections on the other events. No new state is justified by this comparison.
- **04 and 16** — Propose a path for the changed input to affect the selected output. The fitted response stays exactly zero, as expected from the disconnected graph.
- **12 and 18** — Review the indirect coupling. Both starts settle under both primary objectives and still give the wrong sign. Test alternatives against the current family with identical budgets and the stricter response objective before adopting a change.
- **06, 13, 14, 15, 17 and 19** — Preserve the originals pending numerical resolution. Model 06 reaches only +7.71 even in the threshold challenge, whose terminal vectors differ from retained vectors. The ordinary alternate starts of 13–15, 17 and 19 do not certify the saved vectors. Models 17 and 19 exhaust the protected budget. The evidence cannot establish irreducible equation error.

The follow-ups were chosen after seeing the primary results. They are feasibility checks, not comparable success rates under a common total compute budget. All training events were used in the previous fits. No validation, test or omitted-event claim is available.

## Reproduce or resume

From the checkout with the original sealed receipts, this command verifies the intake, resumes individual searches and assessments, and writes the final decisions. The full study comprises 48 primary and 12 exploratory fits. No LLM calls or cluster jobs are needed.

~~~bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  PYTHONPATH=src:. .venv/bin/python -m scripts.finalize_training_route_refit --workers 4
~~~

The [primary fits](../../output/orion-training-route-refit-20261214/fits.json), [independent replay](../../output/orion-training-route-refit-20261214/summary.json), [threshold challenge](../../output/orion-training-route-refit-20261214/challenge.json) and [guarded results](../../output/orion-training-route-refit-20261214/feedback.json) are local generated artifacts. Under `guarded` in the last file, each model has `trials` with the two parameter vectors and `result.branches` with the matched trajectories, metrics and checks. The `decisions` field contains the training feedback for all twelve models.
