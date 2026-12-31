# What the deterministic checks establish

[Design](PHASE_C_ROBUST_TRANSFER_PLAN.md) · [Replay](PHASE_C_ROBUST_TRANSFER_REPLAY.md) · [History projection](../scripts/protected_functions/diagnosis.py) · [Graph and boundary checks](../scripts/robust_transfer/preflight.py)

## Why the original pipeline still missed input paths

A check can exist in the codebase without controlling a particular
decision. Three decisions previously used different conditions.

| Decision | Trigger and consequence |
| --- | --- |
| Is a candidate structurally legal? | The [typed graph](../scripts/feedback_paths/graph.py) must include the publicly required paths. It checks declared edges first and fitted activity later. An input allowed to matter for one response need not be declared mandatory for every response. |
| Is a model already incapable of achieving an error threshold? | The earlier [discovery preflight](../src/autoformalism/research/discovery_checks.py) can compare equal forced histories, measure a pointwise discrepancy and bound the mean error. A mean floor below 0.10 passes that historical aggregate threshold even if it explains most of the remaining error. |
| What can another function accomplish? | The [numerical library](../scripts/function_revision/field.py) changes rate dependence on existing inputs. Its local sensitivity does not test a change in topology. The later [routed rule](../scripts/protected_functions/opportunity.py) checks matched histories on the retained library winner. It acts on material missing inputs when the ordinary invitation was declined and the winner has no added function. |

The [new continuation](../scripts/robust_transfer/menu.py) first inspects
the actual routed winner, including one with a fitted function. It
checks proposed deletions and additions before further optimization.
A material match makes a direct dependency eligible for a fit. A
deletion cannot spend a fitting slot if it raises any target's full
history floor by more than the specified tolerance. The original
construction and the earlier language decisions stay fixed.

## What can be checked before fitting

For each output collect all its ancestors through any number of edges,
including feedback through measured outputs. Consider events with the
same measured starts, covariates, hidden preparation and time grid
through time \(t\). When the accessible input prefixes coincide, so
must every prediction at \(t\). This uses shared parameters, a
well-posed deterministic system and agreement of the applied forcing
over the interval. Equality of only the current input cannot establish
equality of the states. A disconnected external signal can matter
through a new edge or a changed preparation assumption. A different
function of just the existing arguments has the same obstruction.

For a group \(G\) of observations constrained to have one predicted
value, use the original positive error weights \(w_i\), including the
variance normalization. Minimize over that one value to obtain

\[
L_G = \sum_{i\in G} w_i (y_i-\bar y_G)^2,\qquad
\bar y_G = \frac{\sum_{i\in G}w_i y_i}{\sum_{i\in G} w_i}.
\]

Sum once over disjoint groups within each output and over outputs.
Allowing a different unconstrained answer in each group is a relaxation,
so the sum is a lower bound for any such graph. To test a particular
omitted input, require agreement of every *other* supplied history.
Those input-specific bounds can overlap. Never add them together. This
argument neither identifies a particular new mechanism nor rules out
other errors in the equation.

For example, the old s09 training match had responses near −0.331
and 0.188. Whatever common prediction the inaccessible graph makes, at
least one of the two absolute errors is at least about 0.26. A
stronger optimizer on the same graph cannot escape that bound.

For a standalone preflight, pass an unparameterized typed graph
containing only `hidden` and `flows`. The packet contains training
records only. The command does not read fitted parameters.

```bash
"$PY" -m scripts.robust_transfer.preflight "$PACKET" "$GRAPH_JSON" "$CHECK"
"$PY" -m scripts.robust_transfer.preflight "$PACKET" "$GRAPH_JSON" "$CHECK" --verify
```

The floor requires no optimizer or incumbent. Deciding whether it
exceeds 5% of the fitted loss requires that reference. A zero bound
may simply indicate a lack of controlled contrasts. The exact check
refuses noisy or incomplete measurements and unsupported preparation
or interpolation. This implementation can miss mathematically equal
histories sampled on different grids.

## Why a valid training rollout can still go negative

A stock that starts nonnegative can become negative when its rate
points outward at zero. A positive gain multiplying a signed forcing
is one common cause. For example, at \(x=0\), the term
\(k y u z\) with \(k,y,z>0\) is negative when \(u<0\).
Other positive terms could still counteract it. Conversely a loss
\(-k x v\) vanishes at the boundary for either sign of \(v\).

The following **secondary diagnostic** was defined during fitting,
after reviewing prior failures and before the new panel's forecast
inputs and outcomes were released. It makes no decision in any arm.

1. Allow arbitrary real external signals. Include nonnegative measured
   outputs, stocks and any other fixed nonnegative hidden starts in a
   candidate invariant subset. The measured start of each constrained
   output must meet its declared domain.
2. At each coordinate's zero boundary, require every incident term to
   vanish or have a provably nonnegative contribution. Use the signed
   gain including the endpoint direction. Count sign-changing factors
   with multiplicity. The positive-width saturation, hyperbolic tangent
   and inverse hyperbolic sine preserve sign. Squared Hill factors are
   nonnegative. Inhibition is positive even at zero. Treat periodic
   factors conservatively. An added expression on that coordinate
   leaves its certificate open.
3. Remove all coordinates that fail the sufficient test and repeat
   until stable. This prevents an assumption about another hidden
   coordinate from supporting a guarantee after its own proof failed.
   The surviving joint orthant is forward invariant while a unique
   finite solution exists for locally Lipschitz dynamics.

An unresolved boundary does not predict a failure. Cancellations and
other jointly inward terms can make the sum safe even if the test
fails. An inward boundary does not guarantee bounded solutions,
accurate forecasts, numerical preservation of signs by RK4 or
physical identity. The exact deployment checks remain in force.

After the verified training lock, profile the routed, polish, direct
and compact primary fits with the following command. The other three
backup policies share the routed equation. The combined policy shares
the compact equation.

```bash
"$PY" -m scripts.robust_transfer.profiles "$P" "$X" "$Y" "$TRAINING"
```

The audit reads training packets and the locked equations only.
`analysis/profiles.json` preserves boundary status, unresolved terms,
history floors, equation sizes, normalized equations and scaling. Every
substitution, including an earlier accepted equation, loses the
primary's scientific status on that schedule.
