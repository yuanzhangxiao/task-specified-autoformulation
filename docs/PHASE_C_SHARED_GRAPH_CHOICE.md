# Comparing whole graphs at the point of construction

20 December 2026, development protocol. This additional comparison preserves
the original [public panel](PHASE_C_PUBLIC_GRAPH_PANEL.md). It addresses a
practical question. If a new graph looks promising, can the constructor choose
it without knowing which inputs will be requested or how it will score?

## Rule fixed for the combined comparison

Run each applicable family once per fitting subset, including the full-data
training fit. Compare whole graphs before reading any forecast request. Keep
every alternative, reason for choosing and numerical fallback in the export.
Give each request a numerical forecast, reverting through the public panel
if the chosen graph cannot be simulated. Make no new scientific approval.

* For a signed feedback task with evidence for sustained oscillations, the
  [self-excited loop](PHASE_C_ORION_STABILITY.md) and
  [lagged inhibitor](PHASE_C_ORION_CYCLES.md) have the same activity,
  integration and command perturbation criteria. Among successful graphs
  minimize the sum of training event NMSE, squared sensitivity to rescaling
  the command and the excess excursion penalty at sustained inputs, with
  ties to the existing loop. Also report each separately. This is a training
  diagnostic, with no theorem that stress penalization predicts extrapolation.
* Where a [compact loop](PHASE_C_CLOSED_RESPONSE.md) is available, compare
  its selected model against the existing panel's primary choice on the same
  fitting events. Require lower mean fitting NMSE, no target with more missed
  shape checks, no newly failed sampled bounds and no loss of any successful
  response comparison for an independently varied secondary input. Keep
  the existing panel when these conditions fail. Also record a stricter
  control requiring preservation of *every* previously successful response
  comparison. Preserve explicit warnings about unexcited inputs in either case.
* For other tasks the original order is unchanged. No test depends on a
  packet name, a channel name, a fold number or a measurement at a fixed
  time. Unknown interpretation, unidentifiable input effects and numerical
  simulation failures remain different outcomes.

Report fitting residuals separately from scores on omitted complete training
events. Compare the original forecast-all baseline, the fixed public panel,
the new alternatives alone, and the shared choice. Keep all denominator
counts, including unchanged cases. A repeated numerical system in different
wording is a check of invariance. It is not independent statistical evidence.
Earlier results motivated the choices and the equation families. Do not
interpret this experiment as validation on previously unseen benchmarks.
