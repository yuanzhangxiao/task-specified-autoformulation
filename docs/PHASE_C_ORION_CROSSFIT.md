# Refitting a response without changing the equations

19 December 2026 · Training-only numerical component for the
[cross-response comparison](PHASE_C_CROSS_RESPONSE_PROTOCOL.md).

The canonical T2-hard fitted graph can reproduce a decrease in glucose when
insulin is administered, while preserving its accurate insulin response. Two
of four bounded refits pass the comparison's shape and protection criteria on
the full training set. Only one event pair isolates administered insulin. This
shows that a parameter change can correct that example. Generalization remains
an open question.

## Using one slot

~~~python
from scripts import orion_crossfit
from autoformalism.research import integrated_forecast

result = orion_crossfit.solve(choice["model"], train_rows, slot=0, max_evaluations=60)
if result["status"] == "fitted":
    forecasts = integrated_forecast.predict(result["model"], prediction_inputs)
~~~

Supply a sealed integrated model and the **same training complement** used to
build it. The caller must establish provenance. The solver validates the seal,
formula, graph, effective sources, fitted coordinates, training identifiers,
layout, scales and frozen values. Matching scales alone cannot prove provenance.
For a graph edit, first bind its current parameters and refresh all metadata.
No slot reads files, modifies the input model or learns from another slot.

The result contains a model only on successful protected training replay.
An ineligible slot lacks the conditions for fitting. An unresolved slot cannot
issue a verified improvement within its allowance. Malformed bindings and
invalid budgets raise errors. A returned fit is a **candidate**. The caller
retains the incumbent, runs independent eligibility and resolution checks,
selects across candidates, and handles abstention. In particular, when a seed
comes from an edited graph, the solver protects that seed. The caller must
also compare it against the original incumbent.

Cache the JSON result by the implementation and dependency identity plus
the diagnostics pin, which binds the protocol, model digest, ordered training
rows, slot and evaluation limit. Resume at slot boundaries. Recompute a slot
from its seed if interrupted. The solver reports fits and optimization points,
including failed and restoration trials, and counts sensitivity sweeps, local
solves and replay checks separately. Allow a seed replay and up to three
checkpoint checks outside the point budget. A check can include additional
removal controls, two-grid replay, independent forecast and interval checks.

## Evidence and optimization

The existing schedule matcher compares events with the same knots, covariates,
initial readings and other inputs. From the first differing input sample onward,
form the observed difference \(d\) and simulated difference \(f\) in the same
orientation for every output. A changed auxiliary excludes the comparison
from the response objective. Existing protections still apply to such pairs.
With no informative fully matched pair, the solver abstains.

Let \(k\) be the first maximum of \(|d|\). For informative pairs the base loss is

\[
  \frac{\sum_t (f_t-d_t)^2}{\sum_t d_t^2}
  + w\left(\frac{f_k-d_k}{|d_k|}\right)^2 .
\]

For quiet pairs use mean squared error divided by training variance and omit
the peak term. Average pairs within each driver and output, then give these
groups equal weight. This keeps one isolated intervention visible beside many
meal comparisons. The pairs can share events and do not constitute independent
replicates. Add the event- and output-balanced absolute training NMSE divided by
the seed NMSE floored at \(10^{-6}\), with multiplier \(a\).

| Slot | \(w\) | \(a\) | Additional emphasis |
|---|---:|---:|---|
| 0 | 0.25 | 0.01 | Joint whole-response refit |
| 1 | 6.25 | 0.01 | First try up to five accepted moves on parameters affecting the largest relative mismatch with zero local sensitivity on other outputs, then reopen the full block |
| 2 | 6.25 | 0.01 | Penalize normalized first-difference errors and local slope error near the strongest observed extremum |
| 3 | 0.25 | 0.25 | Give the absolute trajectories more weight |

The larger peak weight is the squared ratio of the existing relative wave
and peak tolerances. These are development choices. Zero sensitivity here
refers to the current discrete trajectory and can change after a move.

The solver differentiates the initializer, RK4 flow and readout using the
existing tangent implementation. A damped Gauss–Newton step uses these
sensitivities to approximate every waveform and constrain the projected
errors. SLSQP solves the small constrained problem in scaled coordinates.
The original fixed coordinates stay fixed. Applicable certified direct gains
keep their sign and minimum magnitude. A local step can satisfy the tangent
constraints and still violate them on the actual simulated trajectory. The
solver can use up to four charged corrections to restore feasibility with
small displacement in the local response metric. It also backtracks and
shrinks the trust region. A local solver exit alone never authorizes a fit.

Every accepted move must improve the training objective on the search grid.
The solver checks sampled domains, event and target losses, response signs
and previously adequate contrasts. On a pair with a reversed or missing
informative response, it protects the other adequate outputs' curve errors,
values at the observed extremum, and fitted extrema in time and magnitude.
The final checks use the last two improved checkpoints and a midpoint fallback,
without duplicates. They require lower loss on finer replay, the existing
fit protections including landmarks, applicable input-removal checks and exact
agreement with the integrated predictor using initial target readings only.
An existing interval guard remains active. Peak timing is measured at sample
knots. The solver neither certifies between-sample extrema nor establishes
parameter identifiability or optimality.

## Full training diagnostic

For reproduction use the canonical named T2-hard rates public training rows
and the full frozen panel export's selected model. The public packet digest is
`5df68dae3ecd5b3dd1089f473737b2a3ac7d1afd5ed1a149cce861062c3929fb` and the
seed model digest is
`b2ad95a03885e8b14b9cc5e9a0d520f8167e2bcaabf840dcd1cfb0c6d69a1970`.
Run each slot independently for 60 points. Use the comparison's
`measure.describe`, first parent priority, `lookup` and `preserved` on every
replay. No other packets or omissions were used here.

The 16 events have 301 samples each. The graph has 26 adjustable coefficients.
The search used eight RK4 substeps per interval and replay used sixteen.
There were 55 meal pairs and one insulin pair across two outputs. For
`train_015` minus `train_003`, observed glucose mass changed by −1.3466 mg/kg
at minute 85 and insulin by +15.9922 pmol/L at minute 44. Columns labelled
RMSE below divide the paired curve RMSE by the observed difference RMS.

| Fit | Training NMSE | Glucose RMSE | Δ glucose at 85 | Fitted Δ glucose extreme @ minute | Insulin RMSE | Δ insulin peak @ minute | Joint pass |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Parent | 0.06330 | 8.446 | +8.578 | +9.371 @ 67 | 0.3440 | 15.883 @ 44 | No |
| 0 | 0.05895 | 0.346 | −1.078 | −1.173 @ 72 | 0.3318 | 16.046 @ 44 | Yes |
| 1 | 0.05969 | 0.424 | −1.277 | −1.401 @ 71 | 0.3440 | 16.002 @ 44 | Yes |
| 2 | 0.06022 | 0.696 | −0.740 | −0.749 @ 78 | 0.3425 | 16.101 @ 44 | No |
| 3 | 0.05806 | 0.358 | −1.063 | −1.159 @ 72 | 0.3298 | 16.079 @ 44 | No |

All four retained the prior protections and corrected the sign. Slot 0 met
the 20% pointwise limit narrowly at 19.94%. Its trough was 13 minutes early,
inside the observed 80%-height window of minutes 68–105. Slot 1 had 5.15%
pointwise error and its insulin curve error increased by about \(7.3\times
10^{-9}\), within the original numerical tolerance. Slot 2 rejected its last
two endpoints on finer replay and returned a protected earlier checkpoint.
Slot 3 had the lowest training NMSE and missed the pointwise limit at 21.03%.
Selecting by overall NMSE alone would miss the successful repairs.

All four reached the point limit. They used respectively 58, 58, 31 and 59
tangent sweeps, including 28, 29, 11 and 30 restoration solves. Elapsed time
was about 11–16 seconds per slot with two simultaneous single-threaded local
jobs. An independent process reproduced the entire slot 0 result exactly.
No official validation or test data entered this diagnostic.
