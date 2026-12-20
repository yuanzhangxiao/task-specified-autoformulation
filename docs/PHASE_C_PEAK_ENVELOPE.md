# Can coefficient refinement preserve and improve a resolved peak?

This is a secondary development comparison on the full
[public panel](PHASE_C_PUBLIC_GRAPH_PANEL.md). Only a fitting complement with
an eligible [compact response](PHASE_C_CLOSED_RESPONSE.md) has a starting
point. The earlier compact scores and the identity of some remaining misses
are known. The comparison below applies to every eligible complement and
uses no named state, manually picked event, peak time, input or coefficient.

## A certificate on sampled observations

Orient an observed excursion upward. Find the prominent local peaks with
the existing prominence floor, the larger of 2% of the larger of the
observed range and fitting SD, and four times the median absolute deviation
of second differences. Bracket each by its surrounding minima, including
the lowest reading on the way to the first or following the last peak.
Also apply the same rule upside down to the minimum between adjacent peaks.

Consider one such arc \(l,\ldots,i,\ldots,r\) on the recorded grid.
Write \(v_j\) for the signed observation, \(w_j\) for its prediction and
\(H=v_i\) for the observed peak. Use the upper envelope

\[
 c_j=\max_{k\in[l,r]:\,|t_k-t_i|\geq|t_j-t_i|} v_k,
 \qquad c_l=v_l,\quad c_r=v_r.
\]

The inequalities \(z_i=H,\ z_j\le c_j\ (j\ne i)\) define a set of curves
with the observed height, endpoint drop and at least the observed clearance
away from the peak. Between the endpoints the cap is the tightest majorant
that is nonincreasing in distance from the peak. It permits different
ascent and descent shapes. The observed curve is in the set.

* The exact maximum-norm distance to this set is
  \(D=\max(|w_i-H|,\max_j(w_j-c_j)_+)\). Setting the center exactly
  and clipping the other coordinates attains the bound. No smaller change
  could repair the largest violated coordinate.
* Let \(g=H-\max_{|t_j-t_i|>W} c_j\) on this arc, with the gap taken as
  infinite for an empty set. Let \(P=H-\max(c_l,c_r)\). If
  \(2D<\min(g,P-p)\), a local maximum of prominence at least \(p\) occurs
  within time \(W\). The center lies above every sample outside the window
  and more than \(p\) above each endpoint. The maximum over the arc thus
  lies inside the window and must descend by at least \(p\) on each side
  before it can reach any higher peak. Its height is within \(D\) of \(H\).
  This uses prominence on the recorded grid and the *same* oriented trace.
  A low margin, plateau or borderline prominence may leave this unresolved.
  The inequalities never rule out additional peaks elsewhere.
* In the fitter, use squared height error plus the mean squared positive
  cap violations on the rest of each arc. Average arcs within an event
  and use separate blocks for each target. This differentiable squared
  penalty vanishes exactly at feasibility. Check actual peak counts,
  timing, and paired intervention responses by free simulation.

## A local improvement rule

For each nonzero loss block with residual vector \(r_b\) and sensitivity
matrix \(J_b\), minimize

\[
   \max_b \frac{\lVert r_b+J_b d\rVert^2}{\lVert r_b\rVert^2}
\]

over a scaled trust box intersected with the original parameter bounds.
There is a floor of \(10^{-18}\) on the normalizing squared norm, applied
to the **change** divided by that norm. The zero step always gives one.
The subproblem is convex. Any computed value below one implies
\(2r_b^\top J_bd<-\lVert J_bd\rVert^2\) for every included block.
A sufficiently small step therefore reduces every such differentiable
loss. The same first-order argument applies when a squared positive-part
term is exactly at its kink. Backtrack using actual nonlinear rollouts.
When available, simplex weights from the solver yield a local lower bound
by minimizing the weighted tangent to the convex objectives over the box.
Neither a stalled step nor this bound proves global optimality of the ODE.

## Locked comparisons

Use the same protected compact initial model and up to 36 evaluations on
the original grid plus 12 on the refined grid for each objective.

1. One block for each target's level errors.
2. Those blocks plus a block for each secondary input and target with
   informative paired observations. Normalize each curve by the measured
   difference RMS.
3. All these blocks plus each target's extrema loss.

Check both checkpoints on the same fine grid. Keep a step only if it lowers
overall level NMSE, increases none of the above loss blocks beyond roundoff,
keeps the graph and domain checks, and loses no prior successful matched
contrast or pulse-event timing check. Among passing checkpoints choose the
largest minimum relative reduction. Otherwise return the parent. Report
all three choices and their final unguarded iterates. The primary comparison
is the third guarded arm against the original protected model. The three
arms cannot borrow a checkpoint from one another.

Fit and freeze decisions on public complements, issue curves from starts
and supplied signals, verify with an independent adaptive solver and then
score. Report full-training replay and omitted events separately. No held
data set outside the public training packets is accessed.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.peak_envelope.study --workers 2 \
  --source "$COMPACT_ROOT" --root "$NEW_ROOT" "$PUBLIC"/*/
```
