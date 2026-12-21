# What can an open mathematical proposal add?

Prospective development experiment, 21 December 2026. This is a new study.
Earlier sealed studies, production model definitions and benchmark splits
are unchanged. Commit the simulator, prompt, estimator and decision rules
before querying GPT-OSS-20B. Save all selection decisions before generating
any forecast data.

## Three problems

Use 24 independent blocks of three forced scalar systems, one from each
category per block. Hold excitation, linear dynamics, relative size of the
omitted effect and its two weights fixed within a block. The common parent
is an affine rate with known decay. Put \(X=\tanh(u)\) and \(Y=\tanh(v)\).
The evaluator adds an unobserved, centered rate with RMS 0.5 on independent
probes. Its uncentered shape is one of the following.

1. **Unknown coefficients.** \(F(aX+bY)\). The deterministic expansion
   contains this exact family with free continuous weights. Use sine,
   hyperbolic tangent and \(\exp(-z^2)\) equally often.
2. **Unfamiliar composition.** \(F(aP(X,Y)+bY)\). Use \(P\) from
   \(\tanh(X+Y),\tanh(X-Y),\tanh(XY),X/(1+Y^2)\) equally often.
   These use operations already in the previous mathematical language.
   The deterministic generator cannot put a joint transformation of the
   inputs inside a second nonlinear transformation.
3. **New operations.** \(G(aX+bY)\). Use arctangent, inverse hyperbolic sine
   and \((1+z^2)^{-p}\) equally often. Sample \(p\) in (0.2,0.95).
   These previously unavailable operations can now be proposed and fitted.

Sample a in (0.9,4.5) and signed b of magnitude in (0.9,4.5). Balance the
signs. Use generator seed 6219137. Generate ten training and 24 independent
forecast schedules per block using seeds 7219000+i and 8219000+i with
zero-based block index i. Use true decay 0.45, true affine gains
(0.12,0.35,-0.31) and 32-node Gauss integration as in the prior simulation.
Provide the parent, training signals, initial observations and training
outputs only. Use neither group labels nor generating terms to choose what
to propose, fit, accept, or score. Check nontriviality, absence of duplicate
laws on independent probes and numerical integration separately.

### Why the categories really differ

Consider equality of rate functions on an open set. The affine parent,
starting library, and deterministic extensions below, even with arbitrary
finite linear combinations and real coefficients, extend meromorphically
along each complex coordinate line away from the fixed singularities of
their inner single-input functions and the raw input \(\operatorname{atanh}\).
For sine and Gaussian the outer function is entire. For tanh it is
meromorphic. Composing an outer function with a holomorphic inner function
can give poles but no essential or branch singularity locally.

For each of the first three choices of P, hold \(Y=0.6\) and vary X. The
inner function has a pole at \(-0.6+i\pi/2,0.6+i\pi/2\), or \(5i\pi/6\),
respectively. For the rational choice hold \(X=0.6\) and vary Y around i.
The deterministic inputs are holomorphic near these points. The new
composition has an essential singularity for sine or Gaussian, or poles
accumulating there for tanh. For category 3 hold \(Y=0.6\) and vary X
around \((i-0.6b)/a\). Each new operation has a logarithmic or fractional
branch point there. Analytic continuation from the real input interval
excludes equality in both categories. This concerns representability of
the rate on an open domain. Finite schedules may still be fit very closely.

## Same algorithm in each category

Use one prompt and one fitting procedure for every system. Preserve the
previous 48 fixed input columns and the three mandatory affine columns.
Use the prior training-only diagnostic of reversals, additivity and joint
direction. Include a coarse estimate of the correction surface from that
same polynomial regression. Allow three mathematical expressions in a
single response. The proposer can use standard function names, arithmetic,
real constants and optional free parameters A,B,C. It may define a new
function by a finite expression. Give no list of hidden operators. Record
all responses, including unsupported functions, numerical failures and
truncation. Compile only reviewed mathematical operations. No proposal
text executes. Limit expansion to 512 characters per formula, 128 nodes
and depth 24, with finite real intermediate values of magnitude at most
\(10^{12}\). Domain checks at evaluated points are not proofs on a continuum.

Use three independent request seeds per law via the established rotation
of 100 through 111, one call per draw, maximum 3,584 tokens and temperature
0.8. Use the same cached call for both methods using 20B. Charge it in
full to each. There are 216 physical requests and no model-level retries.

### Matched fitting work

Each method can add six continuously profiled columns. Algorithms make
decisions only with training data. A candidate is a formula with its
specific binding and continuous inner parameters. The actual fitted
outer gain, intercept and input gains are always free.

* Deterministic expansion takes the first six formulas of a fixed stream.
  Apply each of the three existing curves to \(A h(X)+B k(Y)\), starting
  with identity maps, then in increasing sum of ranks of h and k. Rank
  the univariate maps as identity, square, cube, sine, tanh, sigmoid,
  Gaussian. Break ties by the rank of h. Finish with the three curves
  of \(AXY+B Y\). This gives 150 slots in 25 blocks.
* The 20B expansion takes three proposals in the evidence order of the
  argument pair and their three reverse assignments.
* The combined expansion takes the three leading deterministic directions
  and the three 20B proposals in evidence order.
* If a suggestion cannot run, it consumes its slot. There is no second
  request. Always keep the common library. A redundant suggestion still
  costs a slot. Report actual counts. Repeat as a control masking operations
  beyond the previous grammar on the same replies, while keeping free
  weights and decimal constants. This measures access to operations on
  these replies, not how a separate restricted prompt would perform.

Allow 160 profile evaluations per slot. Use fixed space-filling and
directional starts with bounded continuous local optimization in [-8,8]
for explicit parameters. For a formula without free parameters, offer
continuous input scales in the same bounds. At each trial integrate the
response and solve linear gains by projection out of the affine parent.
Keep the best single-term profile in each slot. These parameters then
stay fixed. Refit the affine coefficients and up to three outer gains
together for **every** subset of up to three of 54 columns. There are
26,290 subsets including the empty one. Prefer shortest then earliest
within \(10^{-12}\) training NMSE. Common columns alone supply a reference.
Do not mix distinct deterministic blocks. Use the most accurate training
block, taking the first within the same tolerance. Use eight-point Gauss
integration in training. Check numerical accuracy independently.

### Accounting for inference

The matched fitting experiment grants the same maximum counts, including
one GPU request available to each policy. The deterministic policy needs
no GPU. Also compare under a shared measured service-time allowance. For
each equation and draw, allow one measured response duration plus the
largest CPU charge for one block among the three methods. Count CPU process
time on one numerical thread and charge each second of model service as
one second of CPU opportunity. The deterministic method can continue with
as many of its next blocks as finish within this total, up to 25. Record
the prefix ledger to replay decisions. Report performance at the full
25-block ceiling as a further sensitivity check. Keep separate accounting
for inference, shared preprocessing, and elapsed GPU allocation including
startup. Equal seconds are a scheduling convention, not a price or energy
equivalence. Do not pad elapsed time or discard long or failed requests.

## Outcomes

Use the mean whole-trajectory NMSE on 24 new schedules, divided by training
output variance and excluding the supplied first point. Report all three
strata separately. Average draws within law before averaging laws. Use
10,000 paired bootstrap samples of whole three-equation blocks, seed 6219138.
Report means, medians, differences, intervals and wins within the previous
practical margin of max(0.0001, 5% of the smaller loss). Check influence
of individual blocks. A nonfinite rollout is a failure reported separately,
never a silent substitution. Verify the rate on 1,024 independent probes,
normalizing its error by the omitted term norm. Report approximate recovery
at 1% and numerical recovery at \(10^{-5}\) relative error. Neither proves
symbolic identity. Check the fitter by offering the hidden family in a
separate evaluator-only control with all coefficients unknown. Include
family availability, operation usage and failures alongside error scores.
Do not promote any change on numerical wins alone.
