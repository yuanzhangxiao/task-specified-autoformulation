# Milestone A · What the algorithm and Qwen each choose

Implementation supplement to the [prospective protocol](PHASE_C_TRANSFER_HYBRID_PLAN.md).
Written while the two inference batches were queued, before inspecting model
outputs, fitting the study cases or evaluating any reserved measurements. The
primary outcomes and search limits remain as registered.

## Responsibility and scope

The common method estimates an input–output ODE from one or more sampled
input histories and one measured response. It can discover the input,
memory, functional form and gains jointly. A deterministic control, D, uses
only the supplied numerical histories. Both hybrids, L and LF, can also use
a short public description of the device. The generator can draw on
scientific priors. It has no device identifier for dispatch, example
equation, training answer, simulator, validation score or ground truth in
the prompts. For the generated systems, all descriptions are identical.
Specific input names and source layouts end at the adapter.

1. **Qwen proposes a latent hypothesis.** It nominates an input expression
   and a kind of memory, gives a possible physical meaning, and predicts
   the sign of the largest excursion and how it changes for a doubled step.
   It can leave either prediction open. This is already a structural choice.
2. **L lets the algorithm supply the mathematics.** The algorithm compares
   nonlinearities on either side of each nominated memory and fits rates
   and output gains. Qwen does not choose an equation or its parameters.
3. **LF additionally asks Qwen for mathematical alternatives.** A separate
   call sees the same estimation summaries and just the four enumerated
   fields per validated nomination. It may supply two unary expressions per
   hypothesis. An expression only competes on its proposed pathway. The
   runtime chooses placement, parameter values, inclusion and all other
   terms. Unsupported proposals lose the invitation. No model output is
   executed. No prose is fed to the numerical procedure.

This experiment isolates those two roles on new systems. It uses the
shared graph interface and mathematical reader with a common portable
solver. It cannot confer official Phase C scores on a different method.
One-output projections cannot test interactions among unmeasured outputs,
shared state estimation across measured targets or arbitrary hidden ODEs.

## One constructor for all systems

Use sample time $s=t/\Delta t$. Divide each command by its estimation RMS
(use 1 for zero RMS). The candidate drivers $d$ are individual channels,
pairwise sums and differences divided by $\sqrt 2$, and pairwise products.
For each term take either $v=f(d)$ and $h=R(v)$, or $v=d$ and $h=f(R(v))$.
Here $f(x)$ denotes the scalar expression with $f(0)$ subtracted. Set all
latent states to zero at the start of a record. Carry the trajectory
forward unchanged across a continuation split. The readout is

\[
 \widehat y(s)=b+\sum_{j=1}^{p}g_j h_j(s),\qquad 0\le p\le4 .
\]

| Response $R$ | ODE in sample time, with output |
|---|---|
| Direct | $v$ |
| Integral | $z'=v$, output $z$ |
| Lag | $z'=k(v-z)$, output $z$ |
| Cascade | $z'=k(v-z),\ w'=k(z-w)$, output $w$ |
| Transient | Same states as cascade, output $z-w$ |
| Ring | $z'=kw,\ w'=k(v-z-2\zeta w)$, output $z$ |
| Velocity | Same states as ring, output $w$ |

The sample-time rate $k$ corresponds to $k/\Delta t$ in physical time.
Solve via the exact linear flow for a command held over each interval.
A latent output at tick $i$ depends on commands strictly before $i$.
A direct measurement can also depend on the current command. No future
target or teacher forcing is used. Time constants, initial conditions,
coupling and maps outside this class may matter in real systems.
An integral is allowed to drift.

The ordinary menu is $x,x^2,x^3,\tanh(Ax),\sin(Ax),x/(1+A|x|)$.
Extra maps must be bounded-size expressions in $X$ and optionally $A>0$.
Check the existing restricted arithmetic grammar, finite real intermediate
values, and nonconstant response for at least one of five probe scales
$1/4,1/2,1,2,4$. Use signed probes in $[-6,6]$ and recheck each actual
trajectory. Compare normalized, zero-centered function vectors up to
sign against earlier eligible maps on the same route and against the
fixed menu. Search 129 logarithmic comparison scales in $[1/8,8]$ and
refine the nearest one when a parameter is free. Use distance $10^{-7}$.
Check again at the actual fitted scale. This is a bounded numerical
equivalence check. It cannot prove symbolic novelty or exclude an
approximation by sums of ordinary terms.

## Search and selection

For each outer training set use only its inner estimation subset to
construct, scale and fit candidates. At a given depth let $Q$ be an
orthonormal basis for the current readout including the intercept, and
$r=(I-QQ^\top)y$. For a proposed new column $h$ rank by

\[
  \Delta(h)=\frac{(h^\top r)^2}{\|(I-QQ^\top)h\|^2}.
\]

This equals the reduction in least-squares residual sum of squares for
fixed columns. Screen on up to 1,536 equally spaced rows of the full
causal responses. Discard numerically dependent columns. For $n$ ticks
use 12 log-spaced starts from twice $\max(0.3/n,10^{-5})$ through 3.05
and damping 0.2 when relevant. For oscillations add up to three separated
output spectral peaks at damping 0.06. Start each map at its valid probe
scale nearest one. The screen is approximate.

* Reserve the first four of six slots by numerical rank among ordinary
  maps. A distinct edit has a driver, mode, map, and placement. D fills
  the remaining slots by the same criterion.
* In L and LF, for each nomination find the highest ranked remaining edit
  on that route whose provisional gain sign and isolated step response
  respect all specified predictions. For magnitude ratios from 1.8 to
  2.2 count doubling. Take at most two such edits in order of projected
  reduction. Fill empty slots from the ordinary ranking. Recheck the
  predictions with final gains and report any disagreement. A proposal
  can coincide with a numerical choice, so count sponsored fits separately
  from routes that happen to match.
* At each nonlinear trial recompute **all** gains analytically using all
  estimation points. Vary the newest term's rate and optional scale or
  damping by deterministic log-coordinate search. Earlier nonlinear
  parameters remain fixed. Use rate bounds $[\max(0.3/n,10^{-5}),3.05]$,
  scale bounds $[1/8,8]$ and damping bounds $[0.017,0.94]$.
  Count failed attempts. Stop at 24 distinct trials or when no further
  distinct point is attempted. A fully fixed column takes one solve.
  Continue each round from its lowest estimation error. This is greedy
  search with no claim of global optimality.
* Compare all 24 fitted candidates and a constant on the internal reserve.
  Divide MSE here by estimation variance. Choose the simplest in the
  registered band, breaking ties by reserve loss and slot. Complexity
  charges one per term, latent coordinate, nonlinear map, and free $A$.
  Refit linear gains on all training measurements. If refitting fails,
  try the next candidate in the band, then the training mean. During
  forecasting, a numerical failure substitutes the training mean only
  from the first bad tick of that event onward. Keep every score.

## Supplemental checks fixed before evaluation

The primary comparison matches the numbers of fitting slots and the
per-slot limit. It charges reused fits to each policy. Also replay each
target at the **minimum realized parameter trial count** across D and
both seeds of L and LF. Use the identical profiles up to that limit
including the paid portion of the last slot, ignore all later fits, and
apply the same selection and linear refit. This sensitivity test has
equal trial counts even if different choices require different amounts
of optimization. It does not make screening work or inference free.

Use the command-only reserve to locate the largest predicted gap between
the selected candidate and any **different set of drivers and memory
types** in its simplicity band. Compare at stored estimation gains for
both, with no extra fitting. Report forecast differences as RMS in
training standard deviations. Count values above 0.05 as appreciable for
this diagnostic only. Also record the largest absolute gap in each paired
comparison of the final refits. Resolve ties by the first occurrence.
The observations are opened only after all these choices and all forecasts
are fixed. Neither small observed errors nor correct prediction of a
single contrast confirms the physical meaning of a hidden state.

On the 32 controlled draws, compare nominated and selected drivers and
memory types with the generating role. Check truth of the nominated sign
and doubling on that exact route, holding nuisance drivers fixed and
using the same RMS scaling and step lengths. Report the number of
independent systems as well as any seed counts. These controlled checks
can address physical claims only to the extent encoded by the simulator.
Separate the 16 draws from Orion's earlier families. For each synthetic
stratum report paired mean differences with descriptive 95% percentile
intervals from 10,000 whole-system resamples. The six devices are a
convenience sample and receive direct paired analysis. No adjustment or
model choice depends on any result.

## Boundaries and records

Study commit 9e5a2615 registered the question. Commit 9367c40d separated
the data and Qwen calls. The release digest is
`5da0833e2b236e144d4b7eb425ad89a914e1cfad4f53d08ca3f50ff05cb89b0c`.
The state request manifest is
`ccbd7687830c99b6de7dca596b618e551370c0e0d3a6402d1fd0c48f6a5bd8c3`.
Each job journals its own paid calls. Rebuild dependent requests locally
and verify the exact cache before fitting. Seal each training decision
and the all-case index, then issue and seal the predictions. The scorer
must reproduce them before opening outcomes. All checkpoint and outcome
files stay outside version control.
