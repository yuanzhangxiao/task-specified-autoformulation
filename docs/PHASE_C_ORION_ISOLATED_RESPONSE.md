# Correcting one response with all other forecasts held fixed

19 December 2026 · Companion to the [exact-preservation protocol](PHASE_C_EXACT_RESPONSE_PROTOCOL.md)
and the [joint numerical refit](PHASE_C_ORION_CROSSFIT.md).

## Question and scope

The joint refit corrected a measured reversal and improved the insulin peak,
yet made part of the later insulin response worse. Could the same equations
correct the reversal while leaving every other measured output exactly as
it was? This stricter development control runs separately. It does not change
the earlier study or authorize new forecasts from any abstention.

## Entry point

~~~python
from scripts import orion_isolated_response

result = orion_isolated_response.solve(
    parent, train_rows, slot=1, max_evaluations=60
)
~~~

Supply the original sealed integrated model and the training complement used
to fit it. Independently check the result against that parent. A candidate can
be protected and improve the curve while still failing the response criteria.
In that case `status` is `fitted` and `diagnostics.eligible` is false. An
ineligible or unresolved call has no model. The caller keeps the original if
no candidate qualifies. Reuse the same parent for all four slots. A projected
warm start might remove the reversal and change the nomination.

The callable uses no files, system names, model IDs for selection, supplied
target names for prioritization, or random draws. Store each JSON receipt
under the combined method identity and its diagnostics pin. The pin covers
the protocol version, parent digest, ordered training rows, slot and limit.
For the method identity include the new module alongside the existing
`cross_response.policy.implementation()`. Resume by rerunning only unfinished
slots. The caller verifies provenance, stores decisions and scores omissions.

## Algorithm

1. Obtain the original replay with `audit.baseline`. Nominate the first
   visible, fully matched reversal in `measure.priorities`. Abstain when no
   such contrast exists.
2. Compute the target's full parameter ancestry using `structure.isolated`.
   Exclude unsupported coordinates and the union of every other target's
   ancestors. Follow dynamic, algebraic and hidden initialization dependencies,
   including paths with zero gain at the seed. Public initial readings stay
   fixed. If the difference is empty, report no isolated coordinates.
3. Use the joint solver's damped trajectory sensitivities only on these
   coordinates. Fit the nominated difference from the first changed input
   sample onward. Keep the original protected absolute losses, existing signs
   and adequate responses. A satisfied constraint with a constant local
   approximation can be omitted from the step solve. Check every constraint
   again on the actual nonlinear rollout.
4. Reserve up to a sixth of the budget, capped at ten evaluations, to seek
   the prescribed response region. For each of the last two improved points
   allow one feasibility check and up to four corrections. Minimize displacement
   in the damped local response metric. Enforce the whole-curve relative RMSE,
   fitted extremum size and timing window, and the change at the observed
   extremum. Aim for 90% of the pointwise tolerance internally to allow for
   curvature. Selection thresholds stay fixed. This stage can sacrifice some
   curve accuracy to satisfy the other criteria.
5. Recheck up to three distinct candidates, starting with restored points
   followed by late search checkpoints and a midpoint fallback. Require
   improved finer-grid loss and lower paired relative RMSE than the parent.
   Compare the entire specification, scales, resolution, contract and locked
   coordinates. Compare every non-nominated forecast sample as binary64 bytes
   using a new, initial-readings-only prediction. Require zero maximum change
   separately on the measured replay. Run `audit.assess` with the original
   protections. Prefer qualified candidates, then lower relative RMSE, then
   lower absolute trajectory NMSE. The external comparison repeats its checks.

| Slot | Relative coefficient step scale | Loss from the joint refit applied to the nominated response |
|---|---:|---|
| 0 | 1 | Waveform plus measured-extremum error |
| 1 | 4 | Same loss, wider steps and weaker damping in coefficient units |
| 2 | 4 | Include first differences and local slope, with more weight on the extremum |
| 3 | 4 | Increase the absolute trajectory weight |

The graph restriction is sufficient under the assumptions of the exact
protocol. Equations generating a protected output, their initializers and
every ancestor depend on unchanged coefficients and the same public inputs.
They produce the same sequence through the fixed integrator. The restriction
is conservative. Shared parameters can sometimes compensate on particular
schedules. This solver does not search those combinations. Preserving an
inaccurate feature also preserves its error.

## Development check

Only the [earlier named T2-hard training packet and original model](PHASE_C_ORION_CROSSFIT.md#full-training-diagnostic)
were used for development. The method design, including the wider search and
final correction, benefited from inspection of this packet. This is exploratory.
The automatic nomination was the plasma glucose response on `train_015` minus
`train_003`. The observed minimum was −1.3466 mg/kg at minute 85. The high
response window extended from minute 68 through 105. Eleven of 26 coefficients
were eligible. No equations or initial observations changed.

| Slot | Optimization points | Training NMSE | Glucose relative RMSE | Δ glucose at 85 | Fitted extreme @ minute | Pass |
|---|---:|---:|---:|---:|---:|:---:|
| Parent | — | 0.06330 | 8.446 | +8.578 | +9.371 @ 67 | No |
| 0 | 52 | 0.06226 | 0.676 | −0.759 | −0.899 @ 65 | No |
| 1 | 56 | 0.06150 | 0.439 | −1.113 | −1.300 @ 68 | Yes |
| 2 | 52 | 0.06145 | 0.772 | −1.243 | −1.265 @ 77 | No |
| 3 | 56 | 0.06133 | 0.440 | −1.112 | −1.296 @ 69 | Yes |

Slot 1's uncorrected endpoint had a lower glucose curve error of 0.419 but
missed the required magnitude at minute 85. Its corrected version yielded
17.33% error there and a 3.45% error in its own trough magnitude. The trough
was 17 minutes early, exactly at the lower limit. Slot 3 was 16 minutes early.
All four returned the original insulin series on all 16 events and all 301
knots per event. This includes the original too-shallow secondary dip.

The four slots consumed 216 of 240 allowed optimization points. The point
count includes rejected and restoration trials. Tangent sweeps, local solves,
initialization and up to three replay bundles per slot are additional work.
The second process reproduced all four receipts exactly. With a single CPU
worker, the final run took about 22–25 seconds per slot. Synthetic tests
cover renamed and rescaled signals, a fresh pulse after fitting a ramp,
dependence through hidden initial values, an inactive coupling, and rejection
after changing a single bit on a protected trajectory.

A small relative RMSE difference between two successful slots on this single
matched intervention gives no transfer guarantee. No other benchmark packets,
omitted events or official validation or test data entered this check.
