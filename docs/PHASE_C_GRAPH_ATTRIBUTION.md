# Where do the two predicted peaks come from?

20 December 2026 · Analysis of already fitted compact response graphs

The [compact ODE](PHASE_C_CLOSED_RESPONSE.md) can be audited at two levels.
First ask which parts of the second measured level a given fitted path
adds up to. Then ask how the entire closed system responds when we remove
one incoming term. These questions differ because changing the second
level feeds back to the first.

## A checkable decomposition

Write time and coordinates in the fitted units. Let \(x,y\) be the two
measured deviations, \(h\) the delayed response to the first level and
\(v=x'\) the first equation evaluated on the current simulated state.
Let \(w_j\) be any additional centered inputs. Then
\[
 y'=-ky+q_h+q_r+\sum_j q_j,\qquad
 q_h=kh,\quad
 q_r=k(C+D\ell(x))R(v),\quad q_j=B_{yj}w_j .
\]
On the same rollout integrate \(p_a'=q_a-kp_a,\ p_a(0)=0\) for each source.
If \(Y=\bar Y+\sigma_y y\) then
\[
 Y(t)=\bar Y+\sigma_y y(0)e^{-kt}+\sigma_y\sum_a p_a(t).
\]
Subtracting the two sides gives a homogeneous equation with zero initial
value. This identity uses the existing solution. No source is refitted.
The additional integrals are diagnostic computations outside the predictor.
The implementation checks the instantaneous RHS and the accumulated sum.
No measured output after the start drives any term.

For a deletion, set exactly one \(q_a\) to zero in the second equation and
simulate every equation again with all other coefficients fixed. Deleting a
direct input here leaves any path via the first state intact. This is a
mechanism diagnostic within a particular graph. It does not establish that
a physiological mechanism is correct or that other models cannot fit.

## Canonical T2 hard, event 015

All 16 events were used to fit the following model. The measured glucose
peak and fitted peak are both at minute 68. Measured insulin peaks at 41
and 101 minutes, and the model peaks at 44 and 98. The measured valley
comes at 52 minutes and the model's at 58. The depth below the first peak
is 12.65 and 12.61 pmol/L respectively. The prominence threshold here is
5.51 pmol/L.

| Source along the intact path, pmol/L | Minute 44 | Minute 98 |
|---|---:|---:|
| Starting value and reference | 25.59 | 25.59 |
| Delayed response to glucose level | 75.49 | 267.38 |
| Response to rising glucose | 141.40 | 0.12 |
| Direct response to administered insulin | 18.63 | <0.01 |
| Total | 261.11 | 293.09 |

The response to rising glucose contributes most at the first peak. The
lagged response dominates the second. Even the smaller contribution from
the other input can change the number of maxima.

| Re-simulation after deletion | Insulin peak times in minutes | Insulin NMSE |
|---|---|---:|
| Intact graph | 44, 98 | 0.00439 |
| Remove the delayed level term | 36 | 1.29914 |
| Remove the rising term | 100 | 0.27951 |
| Remove the direct external insulin term | 98 | 0.00388 |

The last row has lower insulin NMSE despite losing a peak. This motivates
reporting count and timing separately. The fitted peak height at minute
44 is about 15 pmol/L above the observed first maximum.

## All events and the omitted intervention

| Canonical compact graph | Mean insulin NMSE, fitted | Peak checks, fitted | Mean insulin NMSE, omitted | Peak checks, omitted |
|---|---:|---:|---:|---:|
| Intact | .00423 | 11/11 | .00701 | 10/11 |
| Remove delayed level | 1.00912 | 0/11 | 1.08289 | 0/11 |
| Remove rising response | .24336 | 6/11 | .26074 | 6/11 |
| Remove direct external insulin term | .00420 | 10/11 | .00701 | 10/11 |

The intact model passed all four double-peak checks with all events in
fitting and three of four with the corresponding events omitted. Neither
the delayed response alone nor the rising response alone passed any of
the four double-peak checks. The group excluding event 015 contains no
varying insulin input in fitting. Its graph has no fitted direct response
for that input. It predicts the late peak at minute 101 and misses the
early one. See the [indistinguishable alternatives](PHASE_C_UNEXCITED_PATHS.md).
A direct term estimated using event 015 cannot be imported into this fold.

Results also cover the perturbed and renamed versions. The compact parent
is analyzed in every case, even where another graph won. It passes 10/11
insulin checks on the full perturbed packet and 8/11 under omission. In
the latter setting it misses a small early maximum in event 002, the first
peak in 015, and the dominant maximum of event 010. The three ordered peak
times of event 010 are within six minutes, but the middle peak is taller
than the last in the prediction. The primary policy keeps a different
parent in eight requests in the named perturbed packet and passes 6/11.

Across 128 model-event evaluations, including full fits and renamed copies,
the reconstructed sum agreed to within \(1.63\times10^{-11}\) fitting SD
and the intact integration agreed with the prior prediction within
\(5.88\times10^{-6}\) fitting SD. The procedure has no per-task name or
event logic.

## Reproduction

Use the same directories and interpreter as the [main study](PHASE_C_SHARED_GRAPH_RESULTS.md).
The audit resumes from sealed graph and trajectory receipts.

```bash
python -m scripts.graph_attribution --root "$B/joint" --base "$B/fresh" --compact "$B/closed" --out "$B/effects" --workers 2 "$P"/*/
```

Audit record `399d7ec5b722a180d92c5d8768c4479837996e75fbce0da5e92ee2ac488ccf82`.

## Sensitivity to the peak definition and peak heights

On the 11 informative canonical meals, using prominence thresholds of 1%,
2% and 5% gave the same *number of passing omitted events* for the selected
graph, 11 for glucose and 10 for insulin. The earlier insulin model passed
0, 0 and 2, respectively. Changing the threshold can change which peaks
enter the comparison. The full-data fits are more sensitive. Insulin there
passed 9, 11 and 10 across the same thresholds.

At the primary 2% threshold, average absolute errors in the height of the
largest observed peak decreased from 7.67 to 1.78 mg/kg for glucose and
from 23.99 to 4.79 pmol/L for insulin on omitted meals. Compare the highest
observed and predicted maxima within each event. Each meal gets equal
weight. Smaller peaks can still be substantially misestimated.

| Omitted event | Measured insulin peaks (minute, pmol/L) | Predicted insulin peaks (minute, pmol/L) |
|---|---|---|
| 005 | (41, 475.1), (95, 583.1) | (39, 545.8), (87, 575.2) |
| 009 | (89, 306.5), (131, 295.5) | (87, 309.7), (129, 294.1) |
| 010 | (151, 231.8), (205, 224.0) | (149, 229.1), (202, 221.6) |
| 015 | (41, 245.8), (101, 297.7) | (101, 299.6) |

Event 005 passes count and timing but exaggerates the first maximum by
70.75 pmol/L. Its prominence (the height above the limiting neighboring
trough) is 75.70 rather than 14.25 pmol/L. A peak-height criterion and
a peak-count criterion answer different questions. This is a retrospective
diagnostic with no new fitted or selected parameters.
