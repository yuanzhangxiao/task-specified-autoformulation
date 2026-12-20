# What does an accurate curve say about a new input?

20 December 2026. Exploratory training-only stress test motivated by the
[all-event study](PHASE_C_ALL_FORECASTS_PROTOCOL.md). This question was chosen
after inspecting development results. It cannot supply independent test evidence.

## Selection and predictions

Scan every public training packet used in the original study. Use only the
request fields. For each external input, find any single event whose removal
leaves the input constant across the remaining events and times. Require a
change away from that value in the removed event. Find every control event
with the same measured starts, grid, other external inputs and fixed quantities.
Record any differences between supplied auxiliary histories. If more than one
control matches, keep them all. If controls are missing or fewer than two
fitting events would remain, record that limitation.

Omit the exceptional event and all its matched controls together. Rerun the
same construction, fitting, numerical continuation and forecasting policy.
Also use the previously frozen fit to all training events as an in-sample
comparison. Never use that comparison to select an omitted-event model.
In each arm forecast the exceptional event, its controls and an artificial
request obtained by resetting only the exceptional input to its constant
value. Retain every event prediction even if the selected method differs
across requests. Attribute differences within a single model only if the same
method succeeded. Lock the predictions for all packets before scoring.

## Scores and interpretation

Compare post-initial event NMSE, normalized in both arms by the omitted
experiment's fitting subset. For every target, subtract the control curve
from the exceptional curve, starting at the first sampled input difference
or the first post-initial sample, whichever is later. Record the first
maximum absolute observed contrast and the prediction at that time. Compare
the entire contrast by the ratio of the error norm to the observed contrast
norm. Leave this ratio undefined for a zero observed contrast.

For the same fitted model, write \(f(u,x)-f(b,w)\) as

\[
 [f(u,x)-f(b,x)]+[f(b,x)-f(b,w)].
\]

Here \(u\) is the changed input, \(b\) its constant value, and \(x,w\) the
supplied auxiliary histories. The initial values and other inputs agree.
The first term describes model sensitivity at fixed supplies. The second
isolates differences attributable to the supplied histories. An artificial
combination may be physically unavailable. The exact-input comparison has
\(x=w\). Neither contrast alone identifies the underlying biological mechanism.

If the observed input equals \(b\) throughout fitting, adding a term
\(\beta (u-b)\) to a right-hand side changes no fitted trajectory under
the same initial conditions and well-posed dynamics. Within a family allowing
this coefficient to vary independently, training cannot identify it. Retain
that limitation alongside every forecast. No changes to the scientific
assessment or official validation and test partitions are involved.
