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

## Evidence after locking the predictions

The training decisions and both forecast ledgers above were recorded
in `46730406` before outcome generation. The two follow-up studies
answer different questions. Only the ordinary fits made forecasts.
The separate equality-constrained refits used additional work to test
whether the new graphs were capable of the observed behavior.

### Training evidence for a graph change

| System | Starting NMSE | Best further term in original menu | Best added feedback | Chosen by the check | Calls, original menu / feedback |
|---|---:|---:|---:|---|---:|
| Hard device | .017831 | .016232 | .015023 | Keep starting fit | 152 / 289 |
| Rotating oscillator | .000334 | .000238 | .000315 | Keep starting fit | 362 / 400 |
| Feedback cascade | .107426 | .104668 | .098996 | Add measured output to memory derivative | 125 / 295 |

The table reports all six research trials per system. None failed
integration or admission. One feedback trial on the hard device and one
original-menu trial on rotation reached the call limit. Only the cascade
would pay for its three feedback trials under the diagnostic rule. For
the other two, no order contradiction above numerical resolution means
the data did not compel this extension. The smaller training errors in
those two rows illustrate what the rule does not optimize.

In the cascade, the run starting at −.16 rose to .064924 at time 1.2.
The run starting at −.02 reached only .053690, under the same input
through that time. A second pair reversed at time .9. **Both pairs involve
event 003.** The check found evidence on 7/8 single deletions and 5/8
grouped deletions. Removing 003 removed the only evidence available
to this particular test. The automatic decision used all eight events.

The strongest reversal requires at least .005617 absolute error somewhere
in any graph with no path back to the measured state, under the stated
assumptions. The entire order constraint guaranteed only .00000582 NMSE
on the training data. This small lower bound cannot explain the full
training loss. No claim about the true hidden state names follows.

### Is the new graph capable of the observed reversals?

The selected edge entered the input memory with fitted coefficient
.06521. The model still gave the wrong direction at both training
observations. Here the difference means output from the lower start
minus output from the higher start. Positive means the order reversed.

| Training comparison | At 1.2, 000 minus 003 | At .9, 003 minus 002 | NMSE |
|---|---:|---:|---:|
| Observed | +.011234 | +.006028 | – |
| Previous graph | −.01374 | −.03506 | .107426 |
| Add output to memory, ordinary fit | −.00790 | −.02387 | .098996 |
| Same equations with both differences constrained | +.011234 | +.006028 | .112927 |

Requiring the two values during fitting also succeeded for feedback
into activation and inhibition, with NMSE .113179 and .109445. All three
reached their extra 180-call limit. The largest discrepancy between
required and independently simulated differences was .000021 training
SD. The experiment establishes feasibility for three different graphs.
It neither identifies a unique edge nor proves any minimum cost of
reproducing the reversals. When a small effect matters, the optimizer
may need to preserve it explicitly even after construction allows it.

### New paired schedules

Average equally over the 16 commands. Each command contributes the mean
of its two post-start NMSEs. Difference error uses their difference
trajectory divided by the same training SD before squaring. A robust
crossing exceeds twice the numerical tolerance. For rotation, nine
raw reversals were below \(8\,10^{-12}\) SD. None exceeded the threshold
of .002 SD. Simulator replay on the two training panels differed by
less than \(8\,10^{-10}\) SD. All models produced both verified
trajectories for every pair.

| System | Forecast | Mean NMSE | Difference error | Crossings / 16 |
|---|---|---:|---:|---:|
| Cascade | Simple refit | 1.320210 | 1.431884 | 0 |
| | Previous broad model | .809317 | 1.441715 | 0 |
| | Further original term | .745857 | 1.441625 | 0 |
| | **Feedback, selected** | **.602892** | **1.008061** | **16** |
| | Simulated | – | – | 16 |
| Rotation | Simple refit | .163734 | <1e−15 | 0 |
| | **Previous staged model, selected** | .002154 | <1e−15 | 0 |
| | Further original term | **.000750** | <1e−15 | 0 |
| | Feedback | .000884 | .000051 | 16 |
| | Simulated | – | – | 0 |

For the cascade the selected feedback model improved average NMSE
on 14/16 pairs relative to the previous graph and 15/16 relative to
one more original term. Even so, its worst pair was slightly worse
than the previous graph's worst pair (1.163 vs 1.143). Mean peak
overtaking was .884 SD against 2.524 observed. A reversal anywhere in
the run is a weaker condition than reproducing the right time and
size. Thus all 16 new pairs can cross even though the same model missed
the two specific training observations. The lower bounds on NMSE on
these new commands are .196353 for preserved order and .198177 for
the more restrictive shared difference. They do not account for all
remaining error.

A later sensitivity check accounted for repeated prefixes. On 12 of the 16
cascade schedules the observed reversal was already present before the
first change of input. These are not 16 independent discoveries of a
mechanism. Starting each score at the first changed input knot and keeping
all earlier choices fixed gave .845265 for the previous graph, .762464
for one more original term and .604219 with feedback. The latter beat
each alternative on 14 of the 16 schedules. This descriptive calculation
does not replace the original forecast comparison.

For rotation, feedback would have reduced the original model's NMSE
but introduced false crossings averaging .0118 SD in peak size. The
check avoided those. A further original term did better still. The
decision whether the **graph needs to change** can therefore be
separated from deciding whether to optimize an existing family further.

These two control systems are small, observed during development and
structurally related to the admitted task class. Neither constitutes
an external evaluation of the hard device. No search rule was adjusted
using these paired outcomes.

## Reproduce

For each public packet let `public` point to its training directory,
`full` to the complete training fit in the family study, and `run` to
a new output prefix outside those directories. The modules check input,
model, code and receipt identities and resume from matching checkpoints.

```bash
python -m scripts.graph_family.return_study --public "$public" --full "$full" --root "$run-return"
python -m scripts.graph_family.feasibility --public "$public" --full "$full" --fit "$run-return" --root "$run-feasible"
```

Only the two separate synthetic controls have scoring generators.
First issue and lock both forecast sets. Then use the corresponding
generator name, `rotation` or `feedback`, for scoring only.

```bash
python -m scripts.graph_family.paired_starts --public "$public" --full "$full" --fit "$run-return" --root "$run-paired"
python -m scripts.graph_family.paired_outcomes --system "$generator" --public "$public" --full "$full" --fit "$run-return" --issued "$run-paired" --root "$run-scored"
```

The score receipts are `f7c7d68a95af525b86467951ea1a2544fa75a57f6fff33d8613cc0c81eaf5db9`
for rotation and `c3490c4d43686e33ef08d58d981d00e231cffe44b8b616830f6372467117145d` for the cascade.
