# Alternative input pathways that cannot be distinguished in a fitting subset

We treat each graph as a hypothesis. This diagnostic does not post-select a
new forecast and does not use targets from an omitted trajectory to propose
an edge, a sign or a gain.

Consider a continuous piecewise linear input $u$. If $u=c$ at every knot
in every fitting event, it equals $c$ throughout their time intervals.
Start from an ODE $\dot x=F(x,v)$ and retain its initialization. Consider
adding the term $a(u-c)$ in one component of $F$. For every real $a$ the
entire vector field on those events is unchanged. The same holds after
substituting an edited right hand side into another equation. Under ODE
uniqueness, observed and hidden trajectories are identical. All gains have
the same likelihood under any common observation model conditional on
these trajectories. The data cannot update the odds between these two
fixed hypotheses. A prior or additional constraints can still favor some
hypotheses.

When $u$ varies, the forecasts can separate. For two feasible completions
$f,g$ and any forecast $r$, the triangle inequality gives
$\max(\|r-f\|,\|r-g\|)\ge\|f-g\|/2$. If either completion could be true,
no estimator can guarantee smaller worst-case error over this pair.
There is no lower bound on the error against an unknown third system.

## Protocol

1. Scan all decisions of the [compact study](PHASE_C_CLOSED_RESPONSE.md).
   Before reading requests, identify unvaried external inputs from fitting
   data alone and check them against the recorded graph and starts.
2. For each such input with an empty connection list, try one port at a time
   into each output equation. Use both signs and thirteen dyadic fractions
   of the parameter bounds (including each endpoint). Require a successful
   structural audit without outstanding missing clauses. Verify the zero
   regressor and high- and low-gain training replays. Return a partial search
   warning if more than one edit is needed.
3. Seal all alternatives. For requests with new excitation, issue every
   sensitivity curve and replay with an independent integrator. Record
   numerical and domain problems. No signal-specific bounds are introduced.
   Gain units on a constant input are arbitrary. This family is a structural
   illustration, not a prior or a calibrated uncertainty interval.
4. Only after locking the curves, inspect which peak counts they imply using
   the same retrospective check as the main study. Preserve both hypotheses
   when they disagree. Neither the reference outcome nor which curves match
   it can change model selection. No official split is opened.

## Results

Four fitting subsets had a supported compact model with a required input
that did not vary. They represent the same omission on the two numerical
variants and their anonymized presentations. Each yielded 52 alternatives
with no outstanding structural clause. All checked training replays agreed
exactly. We refined the time step on three difficult forecasts per packet
without changing a coefficient, until the difference from DOP853 was below
0.001 fitting standard deviations. All simulated. Three alternatives in the
canonical setting and two in the perturbed setting violated sampled signs.

On the canonical infusion event, 31 of the remaining 49 predicted one
prominent insulin maximum and 18 predicted two. **These counts do not
estimate probabilities.** For a concrete example, send the constant input
to insulin production with a positive gain of 15.625 in the normalized
equation. It gives 245.11 pmol/L at minute 44 with only one prominent
maximum at minute 101. Doubling the gain to 31.25 gives 257.24 pmol/L at
minute 44 and two prominent maxima at minutes 44 and 100. Both positive
gain models pass the same pathway and sampled domain checks and reproduce
the same 12 fitting events as the original. The larger gain cannot be
inferred from those 12 records. Even the direction and the destination of
the effect need evidence beyond this restricted design.

```bash
.venv/bin/python -m scripts.unexcited_paths --source "$COMPACT_ROOT" \
    --root "$SWEEP_ROOT" --workers 2 "$PUBLIC"/*/
```

The profile is a companion to the compact graph constructor. The proof
applies to any additive external port with a constant regressor. The code
currently generates additions for the two-output pulse family only.
