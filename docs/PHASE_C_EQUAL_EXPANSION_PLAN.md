# Equal budgets for extending a rate equation

Prospective development protocol, 21 December 2026. This is a follow-up to
[the compact diagnostic](PHASE_C_COMPACT_DEPENDENCIES.md). Lock this design
before drawing the panel or obtaining new proposals. No registered benchmark
observations enter this study.

## Question

Does spending half of a fixed search budget on each proposal source give
better forecasts of *new schedules for previously unseen equations* than
spending the entire budget on either source alone? Previously we combined
two full searches after inspecting their scores. Here the choices, total
search work and scoring rule are fixed in advance. The estimated quantity is
performance of a **single** call, averaged over three repetitions. There is
no best-of-three selection.

## Draw and separation

Use 72 noiseless, forced scalar ODEs. The common parent has a known stable
decay, a free intercept and two free input gains as in the previous simulation
study. Only the omitted rate varies. Sample 24 each from the following three
populations with NumPy's default generator seeded with 6122191.

1. One nonlinear function of an integer-weighted sum or difference, allowing
   divisors. Outer functions include sine, tanh, sigmoid and Gaussian.
2. A composition of transformed arguments, one of sum, difference and product,
   and an outer transform. Include square, sine, tanh, sigmoid, identity
   and Gaussian. Both of these groups must pass the existing grammar.
3. Smooth interactions with an outer function beyond the supplied operators
   (arctangent, inverse hyperbolic sine or a fractional power envelope).
   These probe approximation when literal recovery is unavailable.

Alternate coordinate scales 1 and 3 within each group. Normalize the centered
extra rate to RMS 0.5 on independent input probes. Reject unsafe, negligible,
additive and numerically duplicate individual effects, including proportional
copies of earlier controls, both earlier panels and single wide terms. Check
both input orders and the two available scales. Use no fit or forecast results
to accept a draw. A finite probe screen cannot prove symbolic novelty. A sum
of several wide terms may still fit the equation.

Use independent schedule seeds 7122000+i and 8122000+i for equation i.
Provide ten whole training events and keep 24 new schedules for scoring.
Integrate the simulator by quadrature and the fitted model by eight RK4 steps
per observation interval. Fit the initial affine parent and extract the
same training-only diagnostic, with no simulator identifier, formula,
random seed or evaluation trajectory supplied to either proposer. Commit the
generator, proposal interface and fitting policy before calling the provider.
Seal all training decisions, including all budget checks, before scoring.
Only the evaluator can use the generating rate for comparisons.

## Allocation

Use the existing compact guided prompt and the original projection rule.
The latter tries three curves of a small-integer projection of the argument
pair inferred from the residuals. Give 20B the same direction, reversal and
additivity evidence. Use GPT-OSS-20B, temperature 0.8, at most 3,584 output
tokens, seeds 100 through 111 rotated by four between repetitions. Reuse a
single cached answer between the two methods using 20B. Account for a full
call for **each** policy. No retries on a bad answer. In total, at most 216
physical requests in nine blocks. Each reply proposes up to three analytic
families. Compile all proposals through the existing restricted grammar.

The shared wide library has 48 distinct columns after removing a proportional
duplicate. Generate bound columns by cycling through families, trying two
different inputs before repeated inputs, both orientations and both scales.
Skip zero and proportional columns using a fixed, data-independent probe.
When there are too few distinct columns use a common deterministic reserve
of simple compositions, round-robin in a fixed order. Report reserve use
and repeat the comparison with reserve columns disabled. Bookkeeping and
ordering do not use the truth, case index or the observed losses.

Each policy receives **two disjoint blocks of six new columns**. The first
12 accepted columns from a single source give its first and second blocks.
For the combined policy allocate six from 20B, then six from the deterministic
stream skipping collisions. Use the same reserve rule. Each block permits any
subset of at most three terms from its six additions and the shared wide
library. Refit all free gains for every subset. This gives 18,473 common
subsets plus 7,817 unique further subsets per block, **34,107 distinct fits**
per policy and repetition. Choose the best fit of each block by training
NMSE with the existing subset tie rule. Verify the two winners by direct
rollout. Select by lower training NMSE, keeping the first within 1e-10.
This lets the combined policy keep 20B on numerical ties. Invalid suggestions
never remove an existing model. Cross-arm caching is an implementation
optimization. Each policy is charged for its full standalone search.

Predeclare three secondary checks.

* Pool each policy's same twelve columns to allow mixtures even across the
  two blocks. All policies now get 36,051 subsets. Compare separately.
* Count inference against the budget. There is no hardware-independent
  conversion between a GPU call and a CPU fit. Price a call at 2, 6, or 30
  blocks of six additional columns. At each price let the deterministic
  method use the corresponding 4, 8, or 32 total blocks from the same stream,
  while the other policies retain two and one call. Record measured time and
  tokens separately. No idle calls to force equal consumption.
* Report the reference with only the wide library, and the previous more
  expensive rule choosing between both complete two-block searches. These
  are context, outside the primary comparison.

## Estimation

The primary loss is the mean across equations of the mean across seeds
of the 24 new-event NMSEs, using the training output variance, excluding
the supplied initial sample. All comparisons are paired on identical
equations and schedules. Report paired differences, medians, changes after
leaving each law out, and stratified 95% percentile bootstrap intervals
(10,000 resamples of whole laws within groups, seed 6122192). Include
all three draws together in each resampled law. Intervals describe this
simulation mixture. No inference about the full benchmark population is
intended. Show counts at a 1e-10 numerical margin and at a practical
margin of max(0.0001 NMSE, 5% of the smaller loss). Report seed sensitivity,
forecast failures, and numerical recovery of the omitted effect on separate
probes. A close forecast alone does not identify the formula.

Do not promote a combined policy on a numerical win count alone. Check
whether improvements survive removal of the single most favorable equation
and whether the pricing or the mix of equations changes the decision.
These runs evaluate one expansion step conditional on a known parent class.
They do not authorize a change to registered predictions or an opening of
any official validation or test split.
