# Calibrate one external input while preserving earlier responses

20 December 2026 · Training-only follow-up to the [coupled response](PHASE_C_CLOSED_RESPONSE.md)

## Motivation

In development, the coupled model reduced the mean error of the predicted
levels and improved the number and locations of peaks. A pass on an
intervention check does not imply that the numerical error decreased.
The fitted model for one pair predicted +17.36 for a +15.99 difference
at its strongest sample. Its predecessor predicted +15.88. Exploring just
the two direct coefficients can match both signed differences at their
extrema while worsening the first output's response over time. This
motivated the comparison. Both the data and earlier fits are known, so
these are development results. No claim of an independent test.

## Rule set before fitting the extensions

1. Take the selected compact two-output model, with an existing external
   input connected additively to one or more rate equations. Nominate each
   such input for which the fitting data have an informative matched
   contrast. Require equal sampled schedules on the other inputs, identical
   available auxiliaries, fixed covariates, equal initial targets and the
   same time grid. The two assignments of the varying input may both be
   active. Use all qualifying contrasts for that input. Do not hardcode an
   event pair, channel, peak count, unit or time.
2. Freeze every other coefficient. Compare a refit of the original gains
   against one alternative that adds a scalar memory to the same ports.
   In the normalized coordinates let \(w\) be the centered and scaled
   input. Replace each direct contribution \(b_i w\) by
   \(b_i w + d_i h\), where
   \[
      \dot h = \rho(w-h),\qquad h(0)=0.
   \]
   Perform substitutions before evaluating downstream nonlinearities.
   Estimate one positive rate shared by the new contributions. Start
   at one inverse equivalent pulse width (maximum absolute difference
   divided by integrated absolute difference in normalized time,
   median over matched schedules). Use the same range of rates as for
   the existing slow memory, and the existing gain bounds. Both
   optimizations begin at the old curve and have 60 residual evaluations
   each. Fit by nonlinear least squares with exact derivatives of the
   numerical flow. No new adjustable initial conditions.
3. For each contrast take the vector of errors in the response difference
   divided by the norm of the measured difference, plus its signed
   error divided by the absolute magnitude at the largest absolute
   observed difference. Use the same start of the response as the earlier
   checks. Minimize the mean of the sums of squares. For which time to
   protect, use the first maximizer in each observed contrast.
4. A replacement must improve this objective, preserve active prior
   paths and sampled bounds, keep all earlier individual peak and
   intervention successes, and avoid increasing either relative waveform
   error or error at the strongest sample for any qualified contrast.
   No target's mean training NMSE may increase. Check the result on a
   finer integration grid. Prefer a passing simpler refit if its
   objective is at least as good as the augmented model's. Change at
   most one input per model. Never use a failing trial for selection.
   Report all attempts, including failed ones. A secondary comparison
   asks whether an edit would have passed if small level tradeoffs
   were permitted. It cannot change the strict decision.
5. Use every selected compact graph in the primary experiment, supplemented
   with the grouped omissions and the synthetic alternative when available.
   Test coverage on all parents. This is a follow-up to sealed forecasts.
   Lock decisions before the corresponding comparisons. If the input
   never varied in a fitting subset, report this and retain the earlier
   forecast. No score on an omitted intervention decides the edit or
   parameters.

## Protection and limitations

If a supplied input equals its reference at every knot of a request, its
linear interpolation gives \(w=0\) throughout and the unique solution has
\(h=0\). For every choice of these gains and rate the other state equations
and starts then coincide exactly with the earlier system. This proves
trajectory preservation on **all** such commands, including new ones.
The restoration of a matched response on an active event is empirical.
The memory is bounded by the largest absolute centered input seen so far.
At a fixed zero command the additional eigenvalue is \(-\rho\) because
the linearization is block triangular. Stability away from that condition
and the interpretation of the new variable remain open.

With one active intervention in the entire collection, its absence from
fitting leaves no information for a gain update. Its presence leaves no
new active intervention for prediction. Report which case applies.
Improved fitting on such data cannot establish an improvement on new
interventions.

## Direct and delayed fits

Run this extension after the [shared construction study](PHASE_C_SHARED_GRAPH_RESULTS.md)
and the [schedule split](PHASE_C_COMMAND_EXTRAPOLATION.md).
Use a fresh output for each experiment. The exact inputs are training packets.
For the grouped run pass the same packet paths used in that run.

```bash
python -m scripts.graph_gains.study --root "$B/additive-event" --workers 3 \
  --source "$B/joint" --base "$B/fresh" --compact "$B/closed" "$P"/*/
python -m scripts.graph_gains.study --root "$B/additive-command" --workers 2 \
  --source "$B/schedule-extrapolation" "${GROUPED_PATHS[@]}"
```

Among 140 primary decisions, 18 selected the compact graph. Eleven
had at least one qualifying contrast. Two accepted the memory. They
were full fits of the same perturbed dynamics under two descriptions.
Of 32 assignments in the grouped experiment, 16 selected this graph,
eight had a match, and two accepted the memory. Both approvals were
the same perturbed omission with different labels. No plain gain refit
passed. A synthetic response with a different rational nonlinearity
retained its parent with either labeling.

| Full fit | Strongest recorded insulin difference | Prior forecast at that knot | With memory | Relative RMS error across the contrast |
|---|---:|---:|---:|---:|
| Canonical | +15.992 | +17.359 | +16.017 | 0.1467 → 0.1212 |
| Perturbed | +15.191 | +16.830 | +15.196 | 0.2075 → 0.1630 |

The first alternative failed only the target protection. Its glucose
NMSE rose from 0.00308157 to 0.00308537 even though its insulin NMSE
fell from 0.00422810 to 0.00422216. The rejected result is a diagnostic.
This was the only extra candidate that a small relaxation of just
that protection could admit, counting the duplicate wording once.
In the perturbed fit both targets improved. The two training-only splits
had no change in any **omitted** score because the single nonzero input
event could not be in both fitting and scoring. The maximum independent
replay error on accepted predictions was below 0.00000034 training SD.

## A second optimization comparison

The canonical tradeoff suggested one bounded follow-up. Keep the same
models, proposed edits, matching, starts, maximum of 60 parameter
evaluations per arm, and final acceptance rule. Repeat both studies with
`--protect` and a fresh output. Use the known zero-history invariance to
compute constraints on a smaller set of trajectories.

For a parameter vector \(p\), write \(d(p)\) for each fitted contrast and
\(d\) for the measured difference after the change starts. Let \(a\)
be the first maximum of \(|d|\). Include two nonnegative losses per contrast

\[
 W(p)=\|d(p)-d\|^2/\|d\|^2,\qquad
 A(p)=[d_a(p)/d_a-1]^2.
\]

Minimize the average \(W + A\) using sequential quadratic programming,
with each \(W\), \(A\) and each target's mean level error bounded by its
own value at the starting point. Use a small inward relative margin
(\(10^{-7}\)) on positive losses for numerical accuracy. Use the best
feasible improvement evaluated under the budget, otherwise return the
start. Use the same subsequent check on every training event, including
the discrete and path checks. No local optimum or global guarantee is
needed for the final acceptance test.

For levels we may omit any event on which the changed driver is identically
at its training reference. The difference of the two sums of squared errors
equals the difference restricted to all remaining events. Keep the original
per-event normalization, including on unmatched trajectories. Check the
contrast and level derivatives against finite differences. Report both
optimizers including failures. The comparison is developmental.

## Results with separate constraints

Repeat the two study commands above with `--protect` and distinct roots.
The primary candidate counts include both the four omissions and the full
fit. The grouped comparison uses omissions only. The two wordings of a
system do not constitute independent evidence.

| Fit panel | Compact graphs | With a usable difference | Delayed gain accepted, least squares | Delayed gain accepted, constrained |
|---|---:|---:|---:|---:|
| Primary | 18/140 | 11 | 2 | 6 |
| Grouped | 16/32 | 8 | 2 | 2 |

No trial changing only direct gains passed. The six constrained primary
replacements were the two full fits and one perturbed omission, each with
two descriptions. The improvement in that omission was small. Both grouped
replacements were the same perturbed split. A solver returning the original
point cannot produce an improvement, including when rounding changes the
reported loss. The final audit checks the recorded integration grid on
active drives and uses the identical parent trajectory for an identically
centered drive.

For the canonical full fit the new memory changes the predicted insulin
difference at minute 44 from **+17.359 to +15.999 pmol/L** (observed
+15.992). Relative RMS error on the insulin difference falls from 0.1467
to 0.1217. For glucose it falls from 0.1546 to 0.1533. At the observed
glucose trough of the difference curve the new prediction is −1.241
for −1.347 observed. Its minimum still comes seven minutes early.
Level NMSE for insulin changes from 0.00422810 to 0.00422016 and glucose
remains 0.00308157 to eight decimal places. All 15 events without that
intervention have exactly the same predicted curves as the parent.
The check of peak counts and timing remains at 11/11 for each target.

Every omitted score stayed unchanged in both panels. Independent solver
replay of the selected curves differed by less than 0.000006 fitting SD.
These data cannot measure improvement on another active dose. The
calibration remains optional and separate from the primary study.

For a new public packet, use a fresh directory and leave the response
designation to the training pass. The prediction step reuses the saved
decision without any target observations beyond the supplied starts.

```bash
python -m scripts.graph_choice fit --protect-inputs --root "$FIT" "$PUBLIC"
python -m scripts.graph_choice predict --root "$FIT" --out "$OUT" "$REQUESTS"
```
