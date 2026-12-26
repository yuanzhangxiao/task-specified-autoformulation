# Revising latent dynamics under a fixed fitting budget

Companion to the [registered experiment](PHASE_C_FEEDBACK_PATHS_PLAN.md).
This is a training-only development branch of the method. It preserves the
earlier frozen benchmark implementation.

## What can appear on the right-hand side?

Let \(x=(y,z)\) collect measured targets \(y\) and hidden coordinates \(z\).
Let \(u\) contain the permitted external inputs, supplied auxiliary trajectories
and fixed covariates. Every rate may depend on any current component of \(x\)
and \(u\). The deterministic menus use a subset of the permitted edges. An
intermediate process may affect two rates at once. Dynamic cycles are ordinary
first-order ODEs. There is no implicit solve for simultaneous derivatives.

During forecasting \(y(0)\) is measured. The integrator supplies \(y(t)\)
at all later stages, including intermediate Runge–Kutta evaluations. It
propagates each hidden coordinate from a shared initial value. No subsequent
measurement of an output enters any equation. The fitting initializer does
use measured left endpoints to estimate short-interval changes. There is no
such reset in fitting the whole trajectories, choosing a model or deploying it.

The graph language already supported target dependence. For example the
earlier [dynamic term dictionary](../scripts/graph_release/flow_terms.py)
included a target-driven lag. The restricted input filters seen in earlier
selected equations describe a search outcome. The new experiment actively
allocates fits to a larger set of dynamic couplings.

## Graph and process language

Normalize each public level by its maximum absolute fitting value, using one
for an all-zero channel. Let \(s\) be elapsed time divided by one sixtieth of
the median fitting horizon. In these coordinates a process takes the form

\[
 v_j=k_j \phi_j(a_j;w_j)b_j c_j,\qquad
 \frac{dx_i}{ds}=\sum_j S_{ij}v_j.
\]

The incidence matrix \(S\) has one or two nonzeros per column, each \(+1\)
or \(-1\). Tying two entries to the same process maintains its coefficient in
both rates during fitting. A shared flux in scaled coordinates still needs a
physical unit conversion before it can be called a conserved physical quantity.
Each factor is a current coordinate, supplied value, or one. A factor may repeat.
The admitted functions are identity, \(a/(w+|a|)\), \(a^2/(w^2+a^2)\),
\(w^2/(w^2+a^2)\), \(\tanh(a/w)\), \(\sin(a/w)\) and \(\operatorname{asinh}(a/w)\).
The last operator has the internal token `log`. Shaped terms have their
own positive widths. A sketch's signs constrain its gains to be nonnegative.
Some deterministic coefficients are unrestricted. A function of a signed
coordinate can be negative despite a positive coefficient.

A hidden coordinate is a signed deviation starting at zero, a signed state with
a fitted start, or a nonnegative stock with a fitted start. Starts and parameters
are shared across events. The experiment admits at most two hidden coordinates
and twelve processes per proposed replacement. The deterministic templates
use one hidden equation per target, sometimes two for a single target.
This limits the tested numerical constructor to one or two differential outputs
and small input sets whose required couplings fit the process cap. The program
expects a common hidden preparation, supplied piecewise-linear forcing, declared
input use and path, memory or delayed-path clauses. It does not convert arbitrary
algebraic observation models or arbitrary formal languages.

## Algorithm

1. Authenticate the common parent and replay the routes actually used on the
   fitting events. Retain one parent as a scientific candidate only if a single
   supported equation system supplied all its curves. For a numerical policy
   use changes of the measured targets for nomination. Give all three policies
   the same ordered numerical backup.
2. Bind names once to positions by role. Prefer a driver named in the required
   paths. Rank ties by alignment of target increments with current and
   exponentially averaged inputs. Set the reference decay from the median
   across targets of the RMS standardized slope, clipped to [0.08, 2] in
   scaled time. For every target remove the span of the constant, target level,
   chosen input and averaged input from the current forecast residual and from
   each proposed shape. Rank by squared cosine of the residual vectors. This
   uses fitting trajectories and no additional ODE optimization. A nomination
   carries no guarantee of improving the fit.
3. Generate ten input-filter families and six additional coupled families.
   The former vary direct terms, pre- and post-filter nonlinearities, products
   with targets and damping. The latter include return paths, driven return
   paths, nonlinear return paths, a linked pair of states, a shared transfer
   and a shared loss. Coupled outputs retain required cross-target edges.
   The last two motifs use a product nominated by the projection in step 2.
   The exact menus are in [nominate.py](../scripts/feedback_paths/nominate.py).
4. In the hybrid, request one signed graph under each of four instructions
   per public task. Role maps and formal paths are included. Response descriptions
   and names never become executable code. Reject invalid envelopes, unknown
   names, missing equations, duplicate processes and missing formal paths.
   Deduplicate graph sketches up to reorderings of processes, factors and
   latent labels including start types. Each admitted sketch displaces a pair
   of deterministic invitations in seed order. A sign-constrained process and
   an unrestricted coefficient have different fitting domains.
5. Fit each invited graph from two common rate scales, 0.45 and 2.2 times
   the reference decay. The solver bounds gains by the smaller of 100 and
   six times the reciprocal of the largest normalized time step. Widths lie
   in [0.005, 50]. Fitted hidden starts have magnitude at most 100.
   Spend up to 10 of 36 optimizer evaluations matching local increments with
   observed targets supplied at left endpoints, while propagating the hidden
   coordinates. Use the remaining evaluations for least squares on entire
   open-loop events. Propagate analytic sensitivities including initial values.
   Unstable starts shrink within this budget. Failed trials count.
6. Penalize sign violations during optimization. Keep the best numerically
   admissible whole-trajectory iterate. Refine from two integration substeps
   per interval to four and eight. Reject nonfinite values, scaled magnitude
   above \(10^6\), domain violations on either refined mesh, an RMS difference
   above 0.001 fitting standard deviations or maximum difference above 0.01.
   Compare the derivatives of complete sums to detect local cancellation.
   Require active formal paths again. Rank using the eight-step rollouts.
7. Form a single near-optimal band about the best admissible fitting NMSE,
   with width \(\max(10^{-4},0.05\,E_{\min})\). Retain a qualifying parent
   within the band. Otherwise minimize hidden dimension, process count,
   number of shapes and products, error and fixed slot ID in that order.
   Forecast every requested event. Record the original numerical route if
   the primary is absent or the new system fails its deployment checks.
   Seal every response before evaluating omitted outcomes.

The arms assign 20 slots each. F uses all ten filter families. D keeps four of
those families and adds all six coupled families. H shares the first twelve
slots with D. Its remaining eight invitations can go to Qwen. The result is
a policy comparison including the opportunities displaced by each change.
Identical trials are evaluated once and charged equally to all policies that
use them. A solver point is a residual and its analytic Jacobian. An equal
cap does not make all models equally expensive.

## Scientific checks and their limits

* The formal feasibility gate uses the existing dynamic reachability relation.
  A driven target can store history through a return path. Separately, the
  stronger mediation check enumerates simple paths. A feedback loop starting
  at the target cannot supply its own upstream mediator. For exclusivity
  require an active relay and check whether deleting every hidden vertex
  leaves a directed bypass. A possible but inactive bypass remains unresolved.
* On simulated fitting trajectories compute the direct partial derivatives
  of the complete RHS with all other coordinates fixed. For replacements,
  record both extrema and require the maximum absolute partial times source
  range divided by the larger of destination range and \(10^{-8}\) to be
  at least \(10^{-7}\). Signs smaller than the larger of \(10^{-10}\) and
  \(10^{-7}\) times the maximum magnitude are treated as negligible for
  orientation. Parent derivatives come from the independent route replay
  audit. Report scope and magnitude separately. No sampled sign certifies
  global monotonicity. Reversing a hidden coordinate flips both adjacent
  signs but leaves a loop's sign product unchanged.
* A shared loss check looks for one explicitly tied consuming process with
  nonnegative coordinates that depends on both the measured quantity and
  hidden resource. Equal-looking curves cannot certify that tie.
* Three independent readings of each task produce quoted claims. Keep an
  atomic claim only when at least two readings agree and each has a contiguous
  matching quotation after whitespace normalization. Agreement and a valid quote
  do not establish entailment. The interpretation is compared with a separate
  public-text rubric. Graph, fitted sign, observed behavior and physical
  interpretation are distinct levels of evidence.
* Inspect all eligible alternatives in the numerical band for fewer clause
  conflicts and greater supporting evidence without changing any primary score.
  Check the strongest training contrasts, isolated initial changes and sustained
  input shifts. A flat output never counts as return after an excursion.
  These are descriptive checks. No measurement-error distribution, posterior
  probability, equivalence margin on omitted data or mechanism identity is
  inferred from them.
