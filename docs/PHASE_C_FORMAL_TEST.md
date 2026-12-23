# Phase C official test results

23 December 2026 · Milestone 5 · [Registered plan](PHASE_C_FORMAL_TEST_PLAN.md) · [Reproduction guide](PHASE_C_FORMAL_TEST_REPLAY.md) · [Scope of the guarantee](PHASE_C_GUARANTEE_SCOPE.md)

**The frozen primary forecast all 168 events without a failure or a fallback.**
The main test NMSE was **0.0737301**, compared with **0.00989615** on
validation. The median test event scored **0.00429801**. Two fast inputs on
the hard alien device, each presented twice, accounted for **71.7%** of the
total test error. All four forecasts count.

The test is complete. Keep these results out of fitting, selection and
proposal generation. Changes motivated by these findings will require
fresh evaluation data.

## What was tested

The [frozen training algorithm](PHASE_C_FORMAL_FREEZE.md) took formal
interpretations of public tasks and trained one selected model for each
presentation. The evaluation used those same 28 fitted models for every
split. It gave the forecaster permitted input and auxiliary histories and
the initial target observations. It never supplied later target values.
There was no refitting, interpretation by an LLM or selection among the
[development comparisons](PHASE_C_FORMAL_ABLATIONS.md) on test.

| Group | Presentations | Events | Train NMSE | Validation | Test | Complete features | Response checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1 | 8 | 48 | 0.002937 | 0.002020 | 0.008754 | 142/164 | 78/80 |
| T2 | 8 | 48 | 0.007668 | 0.006819 | 0.031666 | 326/436 | 113/120 |
| CSTR | 4 | 24 | 0.000225 | 0.0000692 | 0.001240 | 96/104 | No eligible pairs |
| Alien device | 4 | 24 | 0.040881 | 0.051454 | 0.433912 | 66/148 | 6/24 |
| Detention basins | 4 | 24 | 0.0000575 | 0.0000721 | 0.000118 | 90/92 | 12/16 |
| **All** | **28** | **168** | **0.008911** | **0.009896** | **0.073730** | **720/944** | **209/240** |

The final two columns describe test behavior. They never determine which
forecasts to score. The same 28 variants contributed 408 training events
and 108 [validation events](PHASE_C_FORMAL_VALIDATION.md). The schedules
and difficulties differ across splits. Comparisons of means are descriptive.

**How to read the score.** For each target divide every post-start error
by the population standard deviation of that target over all its training
samples, including starts. Square and average over time, then over targets
within the event, over events in the presentation and over presentations.
Each presentation has six test events, so the test event mean is identical
to the primary mean. The 240 histories contain 73,440 scored samples.
The median presentation mean was 0.0105329. The worst event scored 2.26429.

**Where the schedules came from.** The 24 variants with a previously
reserved test list contributed 144 forecasts with mean NMSE **0.0859988**.
The basin protocol had no reserved list. We fixed six new storm and control
schedules after validation, before generating or scoring their outcomes.
They gave 24 forecasts with mean **0.000118259** across the two basin
systems and two noise levels. The numerical generators, earlier protocols
and related experiments were known to developers. This measures forecasts
on held-out events in familiar systems. It does not test transfer to
unknown scientific domains.

## All 28 scores

Each row shares numerical data by channel role. A is named or functional,
B is obfuscated or opaque. Each basin row has one presentation. Noise 1
uses an error SD of 1% of the clean training SD after the first observation.

| Numerical panel | A | B | Panel mean |
|---|---:|---:|---:|
| T1 canonical easy | 0.00631605 | 0.00631605 | 0.00631605 |
| T1 canonical hard | 0.00661641 | 0.00661641 | 0.00661641 |
| T1 perturbed easy | 0.01290465 | 0.01290465 | 0.01290465 |
| T1 perturbed hard | 0.00917929 | 0.00917929 | 0.00917929 |
| T2 canonical easy | 0.05687385 | 0.02980287 | 0.04333836 |
| T2 canonical hard | 0.01188654 | 0.01188654 | 0.01188654 |
| T2 perturbed easy | 0.05165857 | 0.05904146 | 0.05535001 |
| T2 perturbed hard | 0.01608946 | 0.01608946 | 0.01608946 |
| CSTR easy | 0.0000002522 | 0.0000071213 | 0.0000036867 |
| CSTR hard | 0.00494588 | 0.0000071213 | 0.00247650 |
| Alien device easy | 0.05191792 | 0.05191792 | 0.05191792 |
| Alien device hard | 0.81590644 | 0.81590644 | 0.81590644 |
| Coupled basin, noise 0 | 0.00002066 | — | 0.00002066 |
| Coupled basin, noise 1 | 0.00013188 | — | 0.00013188 |
| Independent basin, noise 0 | 0.00010621 | — | 0.00010621 |
| Independent basin, noise 1 | 0.00021428 | — | 0.00021428 |

Weighting these **16 panels** equally yields **0.0645286**. The membership
determined on training data reproduced the grouping on the new test rows.
The 96 panel and event combinations can also share physical experiments.
Neither 168 nor 96 is an independent sample size. Presentations can differ
in supplied scientific information. A difference between the two columns
alone cannot be attributed to spelling.

## What the trajectories show

### Hard alien device

The fast sinusoid and the input with increasing frequency scored 2.26429
and 2.17861. Each numerical forecast was repeated exactly under the other
presentation. The two inputs stayed within the training amplitude range.
By comparison, the amplitude extrapolation event scored 0.01677. On the
increasing-frequency event, NMSE over consecutive thirds of the 600
post-start samples rose from 0.0362 to 0.1616 to 6.3381. This localizes
the problem to the latter part of that event. It cannot distinguish
frequency, accumulated state error, missing interactions and estimation
error. These observations do not license dropping either schedule.

### T2 insulin response

The prespecified supplementary check pairs the 90 g meal and stronger
infusion (`test_005`) with the meal-only **training** reference
(`train_003`). There is no such control within the test set. The numbers
below are differences between two trajectories at minute 37, when the
observed difference is largest. RMSE measures error in the difference
from infusion onset onward. Units are pmol/L throughout.

| T2 panel | Observed | Predicted A | Predicted B | RMSE A | RMSE B |
|---|---:|---:|---:|---:|---:|
| Canonical easy | +25.549 | −0.188 | +3.820 | 9.786 | 8.057 |
| Canonical hard | +25.549 | +25.239 | +25.239 | 1.287 | 1.287 |
| Perturbed easy | +23.967 | +2.788 | +20.972 | 8.266 | 2.380 |
| Perturbed hard | +23.967 | +24.299 | +24.299 | 1.330 | 1.330 |

All four hard presentations and only the obfuscated perturbed easy
presentation met the response thresholds. On the weaker training infusion
at minute 44 the named canonical hard model had predicted +16.002 against
+15.992 observed, while the named easy model predicted −0.093. Those
differences in behavior persisted. The easy task also supplies auxiliary
histories that change between runs. These are descriptive predictions with
an in-sample comparator. They give no new causal estimate or extra weight
in the primary score.

**Two insulin peaks.** The 180 g meal contributed 77.8% of T2 test NMSE.
The canonical insulin maximum was about 766 pmol/L at minute 93. The
named easy model reached 637 at 79, and hard reached 721 at 89. Hard
predicted two maxima near the observed times but fell 76.39 pmol/L
after the first peak, compared with a measured drop of 35.48. That
exceeded the allowed twofold drop. Across 48 T2 insulin forecasts,
44 passed the main peak timing check, 39 passed height and 47 passed
the final level. Of 28 eligible double peaks the detector found two
peaks in 20 predictions. Only three passed all seven timing and magnitude
checks. A failed pattern check can still include two visible peaks.

### How to interpret the diagnostics

Across all targets, 720 of 944 applicable feature groups passed, including
20 of 72 double-peak patterns. Individual checks passed 1,322 of 1,758
times. A complete feature requires every applicable component. In
particular the detector for two high points looks for a peak followed by
a dip before a larger global peak. It is not a count of all local maxima.

Separately, 168 eligible **pairs** of test events yielded 240 target
comparisons. These counts happen to coincide with the numbers of events
and histories. The denominators have different meanings. We required an
informative response, RMSE at most half the measured response RMS and
absolute error at the largest measured difference at most 20% of its
magnitude. Auxiliary signals changed in 116 pairs. Their associated
comparisons passed 149/164 times, versus 60/76 with unchanged auxiliaries.
No CSTR pair met the design requirements. These diagnostics reuse events.

All 28 selected models represented the registered pathways. The 28
**scientific judgments remained unresolved**. The public specifications
did not supply the observation-error assumptions required for inference.
A path in an equation, an accurate forecast and a statistically defensible
conclusion about the system are three different claims.

## Verification

- The [design](../configs/phase_c_heldout_design_v1.json) was committed
  before test generation. We recorded the [forecast commitments](../configs/phase_c_heldout_forecasts_v1.json)
  before scoring and bound the [score and audit](../configs/phase_c_heldout_results_v1.json)
  afterward. This was a procedural separation within one workspace.
- No complete test request repeated a training or validation request in
  the same presentation. Clock and external inputs alone matched a prior
  training event 28 times and a validation event 16 times. The full
  requests still differed in starts, auxiliaries or other supplied context.
- The evaluator checked 36 reserved reference trajectories and 12 clean
  basin simulations before projecting them to the different presentations.
  The predictor received only its registered source, fitted rules and
  requests. Four-worker and fresh single-worker forecasting gave identical
  prediction files.
- The [separate score audit](../scripts/official_test/audit.py) uses
  Orion's numerical checks for training scales, model identity, initialization,
  errors and intervention comparisons. The feature definitions and their
  per-event outputs use the original evaluator. An additional standard
  library check reproduced the primary and panel means from the CSV files.
- Reintegrating the selected equations using another Runge–Kutta formula
  gave a maximum difference of $2.60\times10^{-7}$ training SD. Refining
  the grid gave at most $1.72\times10^{-6}$ training SD. At the 210 starts
  required to match measurements, the largest absolute discrepancy was
  $4.45\times10^{-16}$ or less. In the 30 other histories, 24 fitted
  algebraic T2 disposal starts differed by more than $10^{-8}$, up to
  0.745 mg/kg/min. Starts are reported separately and excluded from NMSE.
