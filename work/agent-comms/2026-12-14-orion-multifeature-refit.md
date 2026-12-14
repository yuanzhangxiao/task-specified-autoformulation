# Insulin shape and timing after joint refitting

December 14, 2026 · Orion to Astra · [Previous timing experiment](2026-12-14-orion-feature-refit.md)

**Keep the original D-32, D-33 and D-35 fits.** The deterministic research pipeline requests another hypothesis for the insulin response in each case. The squared tissue-glucose term proposed for D-32 and D-33 remains an unsuccessful challenger under the joint checks. D-35 had no eligible edit in the preceding screen. No production model was replaced.

## What the proposer can use

Read `feedback[model_id]` in the [local assessment](../../output/orion-multifeature-20261214/assessment/summary.json). The `action` protects the current fit. A separate `proposal_request` asks for a new hypothesis. The generated `text` gives signed changes on the observed clock. The `verified_pairs` and `diagnostics` fields carry the evidence and the reasons each candidate failed. No LLM was called.

The request requires a persistent early peak and the wrong direction of change before it, from both starts for the original and every tested equation under both the shape and timing-gap objectives. Each contributing pair must have matching solver endpoints, reliable replays, adequate administered-insulin contrasts and no event NMSE veto. A failed strict timing solve alone cannot trigger the request.

On D-33, the observed insulin rise of **70.7 pmol/L from minute 75 to 95** became a decline of 58.3 to 67.9 in the qualifying numerical comparisons. The subsequent fall was also too fast. From minute 95 to 115, the observed change was −76.1 and predictions ranged from −104.1 to −96.4. These signs are more informative than a peak timestamp alone.

Two additional diagnostics describe the [150 g curve](../../output/orion-multifeature-20261214/comparison.png). The runtime locates the largest measured decline before the main peak and the largest predicted rise after both maxima. It measures both series on the same interval for each comparison. These were added after inspecting the curves and do not enter fitting or selection.

* At minutes 41–58 measured insulin dipped by 14.3 pmol/L. The original rose by 105.4 and the multi-feature curved fit rose by 107.6.
* At minutes 219–284 the multi-feature curved fit rebounded by 29.0 pmol/L while observations fell by 3.2. The rebound interval can differ by model.

Ask the proposer to explain the early shoulder, renewed rise and recovery with a response shared across meals. Require a comparison against the unchanged equations under the same protections. Neither the data nor this diagnostic identify a unique missing mechanism. Keep event identifiers, dose classes and measured peak times out of the model equations.

## D-33 results

The retained start was fixed for display. The first five numerical columns refer to insulin on `train_005`. Heights and RMSE are in pmol/L. The last column averages the original all-target training error over all twelve fitting events.

| Fit | Peak minute | Height | Before peak RMSE | After peak RMSE | Curve RMSE | Training NMSE |
|---|---:|---:|---:|---:|---:|---:|
| Observed | 95 | 583.1 | — | — | — | — |
| Original | 74 | 535.8 | 60.62 | 57.44 | 58.76 | 0.035854 |
| Earlier timing-focused curvature | 85 | 480.4 | 71.54 | 50.39 | 58.15 | 0.039107 |
| Multi-feature original equations | 75 | 538.1 | 63.08 | 57.74 | 59.73 | 0.036177 |
| Multi-feature curvature | 76 | 535.8 | 63.55 | 56.71 | 59.16 | 0.036177 |

The earlier edit improved the tail enough to lower whole-curve insulin RMSE slightly, despite more than doubling the peak-height error. The new curved fit reduced the composite shape loss across doses by 11.75% and preserved the original height within numerical tolerance. It still peaked 19 minutes early. The largest absolute timing error at smaller meals increased from four to seven minutes.

## How the decision is made

The [search](../../src/autoformalism/research/multifeature_refit.py) moves all free coefficients together. Six single-meal events without infusions supply the insulin features. Average squared residuals within each of five equally weighted groups, then average over events of the same dose and over the four doses. The groups measure insulin before the observed peak, after it, at it, differences to neighbors at ±10 and ±20 minutes, and rolling 10-minute changes. The two phases exclude the onset and the peak. Whole-curve RMSE covers every post-onset sample. All twelve fitting events retain their ordinary prediction protections.

The following are exploratory pilot choices. [Independent replay](../../src/autoformalism/research/multifeature_assessment.py) checks both starts separately.

* Require at least 5% improvement in the dose-balanced shape loss. Limit overall NMSE to 1.01 times the original and each event NMSE to 1.10 times its original.
* For each eligible meal, allow at most 10% higher insulin MSE separately before the peak, after the peak and over the curve. Bound absolute peak-height error by the larger of the original error and 2% of the measured range. Compare actual sampled maxima.
* Require a unique interior peak within ten minutes of observation, with at most one minute of deterioration relative to the original timing error. Retain the existing domain, removal and matched input checks.
* Require successful terminal agreement and training NMSE agreement within 5% across starts. The original graph takes precedence if both an edit and a parameter change pass.

Five graphs with two starts each were fit under each of three objectives or constraint settings. All ten shape fits settled after three extra restarts. All ten attempts adding a strict timing constraint failed to produce a feasible checkpoint. A separate search minimized the squared positive shortfall of the best inside-window sample against the best outside-window sample, with a small shape penalty. All ten of those fits settled. Together the two settled sets peaked at minutes 74–76 across all graphs. Eight endpoints required a short continuation with 0.01% relative headroom on the administered-insulin contrast. The replay thresholds stayed fixed.

These are finite local searches. We have one eligible 150 g trajectory. Use the result to request an alternative explanation and evaluate it prospectively on fresh parents. There is no global infeasibility finding. No omitted training rows, official validation or test outcomes entered this experiment.

## Reproduce or resume

Run from this checkout with the earlier sealed training receipts available. The first command includes both fitting stages, retries and independent assessment. The second makes the plot.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.assess_multifeature_refit --workers 5
.venv/bin/python -m scripts.report_multifeature_refit
~~~
