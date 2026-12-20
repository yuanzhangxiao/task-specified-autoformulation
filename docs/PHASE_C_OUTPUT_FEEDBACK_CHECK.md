# Can the measured state act only as an output?

20 December 2026. Supplement following the [new-command study](PHASE_C_DEVICE_FAMILY_RESULTS.md).
We had seen the hard device training results, both development simulators
and their earlier forecast errors. Those choices remain fixed. The
obstruction below uses only training starts, trajectories and input
histories. This is a new exploratory experiment, with a separate set of
future commands on the same two related simulators.

## What can be tested before fitting?

Let \(y\) be a measured **differential state** in a well-posed first-order
ODE. Suppose there is no path from \(y\) through another dynamic state and
back to \(y\). Eliminate algebraic definitions first. All its other
ancestors then share a trajectory \(h(t)\) on runs having the same
upstream initial values and the same supplied functions through time \(t\).
The scalar equation on each run is \(\dot y=f(t,h(t),u(t),y)\). Its
solutions preserve their initial order by uniqueness. This holds for
nonlinear \(f\), an arbitrary number of ancestors, and unequal measured
starts. Identical measured starts require identical responses.

An observed reversal by \(d>0\) forces a maximum absolute error of at
least \(d/2\) on the two readings. This bound concerns exact initial values.
If both later readings have uncertainty at most \(\epsilon\), the gap to
explain can shrink by \(2\epsilon\). Initial order must also be known.
A reversal says the graph class, the prescribed initialization or another
premise failed. Under the stated premises a path back through another
state is necessary and its identity is unknown. If hidden starts can depend
on \(y(0)\), exogenous quantities differ, or \(y\) is an algebraic readout,
this inference need not hold. A tie at different starts alone is not a
robust rejection. A difference with identical entire initial conditions
cannot be repaired by ordinary deterministic state feedback.

The [algorithm](../scripts/graph_diagnosis/order.py) groups by the entire
forcing prefix through each knot. Extension by one knot preserves earlier
distinctions. The data must include every input with aligned clocks and
piecewise-linear interpolation. Combine runs with the same other initial
values. Project the measured values onto the nondecreasing sequence in
order of measured starts, pooling ties first. The squared distance is an
exact lower bound for this relaxed problem. Sum over disjoint groups and
knots to bound the rollout MSE from below. A continuous-time ODE has
additional constraints. For \(N\) events, \(T\) times and \(p\) supplied
inputs, the initial sort and incremental partition with pooled adjacent
violators cost \(O(N\log N+NTp)\) expected arithmetic operations besides
the input conversion. Integer and rational costs depend on bit lengths.
Use no fitted values or future outcomes in this check.

## Follow-up fixed before fitting any return paths

1. Use the original four full-training fits on each of the three systems.
   The starting model is the best of those four by the pre-existing
   complete-training decision. Retain that model for comparison. Measure
   the witness on every complete dataset and inside every predefined
   deletion without looking at the omitted responses. This latter audit
   has no vote on deployment.
2. Test the graph containing the **union** of all 144 previous additions.
   If it cannot contain a return path, request a new edge when the maximum
   required correction exceeds the existing numerical tolerance of
   \(10^{-3}\) training SD. This is a development resolution check, not a
   statistical noise model. Retain the raw gaps. With an equal-start
   contradiction at this scale, return an initial-condition conflict.
3. For every bounded hidden ancestor of the output, allow it to receive
   feedback from the normalized current measured state. Add the same
   term to the derivative in each candidate, in turn,
   \[
     \Delta\dot r = c(1-r^2)\tanh(y),\qquad -3\le c\le 3 .
   \]
   Here \(r\) is the candidate hidden state in its own unit interval
   coordinates, either \(M=s m\), \(x\) or \(v\), and the derivative
   uses the fitted dimensionless time. The perturbation is zero at both
   boundaries. Keep the original shared initial values as a rule, the same
   parameter domains and any existing rate pin. Use the same screening,
   objective and solver budget, initialized at the original coefficients
   with zero new gain. Optimize all free coefficients jointly on all
   observations up to 180 calls per candidate. The measured coordinate in
   this equation is simulated from its initial value. Never supply later
   observations to the right hand side.
4. Compare those three trials with three further one-term trials in the
   old menu, ranked from the same point by the existing local criterion.
   Compute both on all systems to show what would have happened with
   unlimited access to either menu. The diagnostic policy tries only the
   return paths when triggered and otherwise keeps the starting model.
   Include the unchanged model as a fallback. Report every numerical
   failure. Use the smallest independently verified full training NMSE,
   keeping the original on ties. Separately report whether the fitted
   trajectory reproduces every robust reversal. If this fails, retain
   the scientific objection alongside the numerical forecast.
5. Before scoring, seal predictions for all arms, including the earlier
   simple refit, for 16 new commands per development system with **two**
   starts per command. Use the existing four shapes, seed 20261220 and
   four draws per shape, alternating signs, the range 30–95%, and the
   minimum and maximum measured starts from training. Report full mean
   post-initial NMSE in training units and error in the paired difference
   (same units) over all schedules. Outcomes come only from the separate
   scoring module. The two other synthetic systems are diagnostic. No
   official validation or test observations are accessed. No further
   tuning or retry with different equations after scoring these outcomes.

### Forecast lock

No new paired-start outcomes were generated before the following
forecasts and choices. Each ledger holds 16 paired schedules for each
of four distinct equations, all with successful numerical integrations.

* Rotating oscillator, staged model retained by the training diagnostic.
  Forecast receipt `fb434adc112ee1004d3f34a010825e4331874cc6db8c704a35c4e0b718ed084d`.
* Feedback cascade, new edge into the input memory selected.
  Forecast receipt `2bbda1bc96fd4b3c37152033b724323f75eb998e051dbd4aa3fb105c81fb04a8`.

After inspecting the training results, a question remains about all three
new cascade models. Each improved the training average and missed both
crossings. Check feasibility *separately* by refitting those exact equations
with the two predicted differences constrained to their observed values
using SLSQP. Keep the prior fit as the starting point and preserve the
domains, shared parameters, rate pin and full-trajectory objective. Use
at most 180 additional objective evaluations for each model and verify the
differences independently to 0.001 training SD. These trials have **no
vote** on any of the locked predictions. A verified point proves feasibility.
Failure to find one has no converse implication.

For the paired predictions, also measure a lower bound on the one-way
family. At an observation where the low-start output exceeds the high-start
output by \(d>0\), the squared error in the predicted high-minus-low
difference is at least \(d^2\). The mean squared error across the two
outputs must be at least \(d^2/4\). In our original family
\(\dot y=S(h,u)-\lambda y\) the difference is also independent of input.
Relax the exponential restriction by allowing *any* shared nonnegative
difference at each time. The mean observed difference across commands
projected onto the nonnegative half-line minimizes squared error in this
relaxation. Both bounds can be evaluated on the newly simulated signals
after issuing all forecasts. They are descriptive, never part of fitting.
