# Communicating missing dependencies to a family proposer

## Study plan, 21 December 2026

The [earlier trial](PHASE_C_FAMILY_PROPOSAL_TRIAL.md) asked GPT-OSS-20B
to suggest three mathematical shapes. Its prompt reported errors separately
by coordinate. [Two distinct interactions](PHASE_C_FAMILY_INFORMATION.md)
can give identical summaries. Can evidence about joint effects lead to
better suggestions? Can a suggestion add something useful to the larger
library when we still choose arguments and coefficients by algorithm?

### Information given to the proposer

Start with the current equations, public task and summaries of training
errors. Compare the original fixed-seed prompt against three changes.

1. **Catalog.** List all ten available shapes and ask for three different ones.
2. **Scores.** Also show signed alignments for single arguments and pairs.
3. **Surface.** Also show a fitted curve and a joint rate surface with occupancy
   counts, the stability of each fit, and no numbers in unsampled cells.

Every suggestion goes through the same restricted grammar, at most eight
operations. The algorithm enumerates assignments of dimensionless arguments
and scales 1 and 3. Each addition has the form \(a[H(X,Y)-H(0,0)]\).
Only the prompt changes. The algorithm never branches on a domain, target
name, benchmark identifier, training intervention or simulator equation.
The implementation currently supports scalar output derivatives without
feedback to other states and additive changes to a selected coupled rate.
The simulator generates artificial examples for evaluation only.

Let \(r\) be training observations minus forecasts at post-initial times.
Weight rows by inverse output standard deviation and the inverse square
root of the number of events, outputs and times in that event. Differentiate
the discrete rollout with respect to each added rate coefficient at zero.
Project both residuals and sensitivities off the adjustable parent gain
columns. Keep the parent fixed when the coupled solver does. For the
projected vectors \(e,d\), report

\[
 s={e^\top d\over\|e\|\|d\|}.
\]

The sign indicates the fitted gain direction. The square is the fraction
of the remaining loss that the best single unconstrained gain can remove in
the linearized problem, by minimizing \(\|e-a d\|^2\). Return zero for
vanishing columns. Report the three most aligned single arguments and
pairs, using degrees one through three. A high score alone cannot identify
a causal dependency or ensure accuracy of the nonlinear rollout.

Fit polynomials of total degree up to five in one or two centered,
tanh-compressed coordinates. Use ridge regression on the projected columns
with penalty \(10^{-4}\) times the largest Gram diagonal. Omit one training
event at a time from this small regression, holding the parent and projection
fixed. Compare each single curve with zero and each pair with separate
additive curves. Rank each by total reduction in omitted error divided
by the original projected loss. This diagnostic can be negative or exceed
one. It is conditional on the fitted parent and uses no independent data.
Display the best in each category after refitting on all events. Divide
by the largest absolute value in the occupied grid cells. Very small
residuals produce a status in place of an unreliable profile.

### Comparisons fixed before sampling

* **Replay.** Reconstruct the original 11 scalar prompts, four blind
  controls and two coupled prompts from sealed training records. Require
  exact agreement with the archived requests. Reuse their replies and
  request each new treatment once per case, 51 calls, seed 100, temperature
  0.2. Match the original three-round scalar search, including the fitting
  and integration checks, and the protected single versus paired coupled
  search. Compare adding three suggestions to the starter and to the larger
  library. Report differences against the same library without suggestions,
  the three fixed additions, the previous prompt and catalog alone.
  Count all cases, including unusable replies. Keep the previous model if
  no valid suggestions are available. Report training NMSE, fine-grid replay
  and preservation of the coupled response. The four controls use independent
  simulated schedules after fitting. Keep these panels separate.
* **Transfer.** Construct 12 additional two-input equations by crossing
  \(g(z)=\sin z,\tanh z,\exp(-z^2)\) with
  \(z=X+Y,X-Y,XY/3,X/(1+Y^2)\). Here \(X=3\tanh u,Y=3\tanh v\).
  Use \(\dot y=0.12+0.35u-0.31v-0.45y+0.7[g(z)-g(0)]\), zero start,
  and the existing independent schedule generator and quadrature.
  Generate ten training events with seed 35021. Fit the three affine gains.
  Keep the equation identity and generating law out of each request. Compare
  catalog with surface at temperature 0.8 in three batches, rotating the
  twelve paired seeds 100 through 111 by offsets 0, 4 and 8. This gives
  three paired samples for each equation and 72 calls in total.
* **Primary transfer endpoint.** Fit the affine coefficients and up to three
  added input terms by exhaustive least squares on training rollouts in
  this linear filter. Use the [previous subset solver](PHASE_C_FAMILY_SUBSETS.md).
  Freeze all choices before generating 24 independent schedules with seed
  35022. The primary contrast is fresh-schedule NMSE of the larger library
  plus surface suggestions minus that of the same library plus catalog
  suggestions. Average draws within each equation, then give each equation
  equal weight. Report all twelve paired differences and absolute magnitudes.
  The search cap and solver are common. The number of bindings and hence
  computation can vary. Compare also against the larger library alone,
  three fixed additions, starter plus proposals, and greedy selection.
* **Specificity and reachability.** Reassign each set of surface formulas to
  the next equation cyclically in the same batch, retaining the recipient's
  fitting data. Compare against correctly assigned formulas. A separate
  positive control supplies the true family after selection. Probe whether
  any proposed shape can match it up to a scalar multiple on independent
  arguments, with relative residual at most \(10^{-10}\). This is a numerical
  check. It gives no symbolic equivalence guarantee.
* **Magnitude.** Report the earlier \(10^{-10}\) absolute win/tie convention
  and sensitivity to illustrative absolute and relative thresholds. A small
  difference is a decision about utility, without a statistical equivalence
  claim. Named and obfuscated variants may share numerical data. Draws from
  a common synthetic generator also share schedules. No benchmark validation
  or test outcomes enter this study.

## Secondary specificity check

Added after seeing the pilot proposals, before retrieving any of the 12-law
transfer replies. A single cyclic reassignment could be unusually good or bad.
Use every transfer reply on every other simulated equation in the same draw.
This adds no LLM calls. Never pool the replies, select the best donor or give
a donor's coefficients to a recipient. Fit each menu on the recipient's training
events only. Verify the diagonal and the prespecified cyclic shift against the
primary study. Report the average fresh error with the correct assignment and
with each of the eleven wrong assignments weighted equally. Keep the primary
surface versus catalog comparison above unchanged.

For each prompt style let \(L_{ij}\) denote fresh NMSE on law \(i\) from
suggestions for law \(j\), averaged over the three draws. Report the diagonal
mean minus the off-diagonal mean. A negative difference favors matching.
Repeat on \(L^{\rm surface}-L^{\rm catalog}\) to ask whether adding
interaction evidence makes the suggestions more specific to their recipient.
Also compare the diagonal with the distribution under a uniformly permuted
assignment of the observed proposal sets. These are descriptive comparisons
of a finite matrix. No distribution of scientific tasks is assumed.

<!-- results -->
