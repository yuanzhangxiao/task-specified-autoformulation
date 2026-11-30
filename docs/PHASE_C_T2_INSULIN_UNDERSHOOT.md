# Allowing T2 insulin to fall below its fasting equilibrium

## Origin of the equations

Codex proposed the earlier fixed basal equation after inspecting the fasting error.
Its [experiment specification](../configs/t2_basal_equilibrium_v1.json) named the
parent and one revised family explicitly. The runtime estimated the basal level
from fitting data, fitted both families, and selected an optimizer start for
each. There were zero GPT-OSS-20B calls. An earlier, separate experiment had a
rule that nominated equations from a predefined set of meal-response families.

For this revision, Codex proposed one state-dependent production term. The
runtime now decides whether to try that term on each fitting panel. It looks for
an insulin measurement more than 1 pmol/L below the lower bound of the fixed
basal equation, \(\min(I(0),B)\). It detected such a measurement in 5 of 8 events
on one fitting panel, 4 of 8 on the other, and 9 of 16 across all training
events. The contradiction establishes a need to change the equation if those
measurements matter. It leaves the choice between reduced production, increased
clearance and other explanations open. No proposer calls were made.

## Equation tested

Write \(h(t)\) for the earlier model's insulin stimulation term. The equations are

\[
\begin{aligned}
\tau_I\dot I_{\rm parent} &= \max\{B,h(t)\}-I_{\rm parent},\\
\tau_I\dot I_{\rm revised} &= \max\{B e^{-k[(G_* - G_p(t))/s_G]_+},h(t)\}-I_{\rm revised}.
\end{aligned}
\]

Here \([x]_+=\max(0,x)\), \(G_p(t)\) is the model's own plasma glucose mass
forecast, and \(s_G\) is its training-data standard deviation. The model uses
observed glucose and insulin at time zero. The fasting references \(B\) and
\(G_*\) are medians of final-hour event means for their respective channels on
untreated fitting events. The full-training estimates are 25.59 pmol/L and
172.59 mg/kg. One fitted gain \(k\ge0\) controls the suppression.

At \(I=B\), predicted glucose below \(G_*\), \(k>0\), and \(h<B\), the derivative
is strictly negative. At ordinary fasting glucose and low stimulation the same
equation approaches \(B\). The forcing remains nonnegative, so an initially
nonnegative insulin trajectory remains nonnegative. Setting \(k=0\) recovers
the fixed basal equation exactly. Reduced production is a modeling hypothesis.

## Fitting the revision

**Registered comparison.** Each arm used the same three starts and up to 1,200
actual residual-vector evaluations per start. Whole-trajectory NMSE for
\(G_p,I,U\) determined the coefficients. The original five-component score
selected an optimizer start. All three full-training revised fits estimated
\(k<3\times10^{-8}\). The selected model had validation NMSE 0.015612 and
missed the single validation dip, as did the basal control. Internally, joint
fitting captured two of nine dips, both from forecasts fitted on the panel
that estimated \(k\approx0.225\).

Holding other coefficients fixed explains part of the fitting behavior. Changing
\(k\) from 0 to 1 improved the prediction in meal event `train_009` from 25.59
to 21.01 at the observed minimum of 21.12 pmol/L. At minute 41 of the untreated
event `train_011`, the prediction moved from 25.59 to 23.39 (observed 22.57).
Overall three-target training NMSE nevertheless rose from 0.020854 to 0.020929.
About 71% of that increase came from the downstream disposal prediction. This
replay evaluates six values of a single coefficient at one fitted endpoint.

**Selection focused on insulin minima.** Each rotation kept its selected basal
parent's coefficients fixed and tried \(k\in\{0,0.1,0.25,0.5,1,2\}\). Each
choice used four selection events. All choices were frozen before assessment on
four other events per rotation. With rotations, each of the 16 training events
was assessed once. All policies share the same fitted parent within a rotation.
There were 96 selection forecasts and 40 distinct assessment forecasts, with
zero additional optimizer calls. A dip is a drop exceeding 1 pmol/L below
\(\min(I(0),B)\). Capture means a predicted dip occurs in the same event.

| Gain rule | Captured / observed | False positives | MAE at observed minimum (pmol/L) | Whole NMSE | Peak timing MAE (min) | Final-hour change MAE (pmol/L) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed zero | 0/9 | 0 | 5.09 | 0.028501 | 20.09 | 5.78 |
| Lowest selection NMSE | 2/9 | 0 | 4.79 | 0.028496 | 20.09 | 5.61 |
| Lowest selection error at observed insulin minimum | 8/9 | 1 | 3.60 | 0.028589 | 20.09 | 4.67 |

All four selection groups chose \(k=1\) by error at the measured minimum.
Under this rule the held-out late-meal prediction at minute 300 was 21.00
(observed 21.12). In the held-out untreated event it was 23.46 at minute 41
(observed 22.57), but the forecast reached its own minimum at minute 6.
The observed insulin first rose to 48.43 at minute 8. The revised model
predicted 20.61 at that moment, heading in the opposite direction.
The missed dip was `train_005`, and the false positive was `train_006`.
An event-level detection can therefore coexist with a substantial timing error.

**Descriptive validation replay.** The internal selection results were used to
export a single full-training model, with its other coefficients taken from the
full-training basal fit. All four forecasts from that export were recorded
before scoring. The validation schedules had already been examined during
earlier development; none included administered insulin. The test split stayed
closed. The replay is a separate assessment from the registered joint fit.

| Four reused validation events | Fixed basal | Gain selected on insulin minima |
| --- | ---: | ---: |
| Captured / observed dips | 0/1 | 1/1 |
| False-positive dips | 0 | 0 |
| Mean absolute insulin error at observed minimum (pmol/L) | 0.86 | 0.28 |
| Whole-trajectory NMSE | 0.015612 | 0.015667 |
| Peak timing MAE (min) | 22.33 | 22.33 |
| Peak rise MAE (pmol/L) | 17.18 | 17.29 |
| Final-hour change MAE (pmol/L) | 11.15 | 9.73 |

On the 75 g validation meal, the measured endpoint was 22.31 pmol/L versus
25.59 for the fixed basal family and 21.35 for the selected gain. This revision
improved forecasts of the downward excursion on these events. Those results
favor assessing both excursions in sequence when comparing stimulated insulin
responses. A model should reproduce the rise before receiving credit for the
subsequent dip on a trajectory exhibiting both.

## Reproduce on CPU

The programs use the existing pinned public training and validation packets.
The result root defaults to `output/t2-insulin-undershoot-20261130`. The
registered and descriptive comparisons have separate receipts.

```bash
.venv/bin/python -m scripts.validate_t2_insulin_undershoot design
.venv/bin/python -m scripts.run_t2_insulin_undershoot run
.venv/bin/python -m scripts.validate_t2_insulin_undershoot run
.venv/bin/python -m scripts.profile_t2_insulin_undershoot
.venv/bin/python -m scripts.select_t2_undershoot_gain
.venv/bin/python -m scripts.export_t2_undershoot_gain
.venv/bin/python -m scripts.score_t2_undershoot_export design
.venv/bin/python -m scripts.score_t2_undershoot_export run
.venv/bin/python -m scripts.report_t2_insulin_undershoot
```

The HTML report includes the forecast plots, per-event errors and fitted
equations. The exported model with \(k=1\) is `fixed-gain/model.json`;
`deployment/revised/model.json` contains the original joint fit with near-zero
gain. Both use `scripts.t2_insulin_undershoot_fits.predict(endpoint, row)`.
