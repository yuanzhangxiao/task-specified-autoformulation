# Separating the family offered from the effort spent fitting it

20 December 2026. Development protocol before running the expanded family.
The earlier all-training fit and omissions, including their errors, informed
the question. No independent test claim. Use the public description and
training trajectories only. Do not inspect the simulator, official validation
or test data, or fit a model conditional on a particular future request.

## Questions and comparisons

1. **Primary, all training data.** How close can a small graph come to the
   observations? Compare the selected whole graph, the better of its two
   competitors, further optimization on the same graph, and the enlarged
   families below. Use equal weights by trajectory and time after the supplied
   start, normalized by pooled training variance including starts. Keep the
   full trajectory and the worst errors. These are descriptive fitting scores.
2. **Optional robustness.** Use four existing disjoint groups and four other
   groups keeping similar commands together. Fit each complement independently.
   Do not use omitted errors to trigger an edit or require successful
   extrapolation for mechanical acceptance. Freeze the predictors, then issue
   responses using starts, time and forcing only, then score. Separate best
   action in hindsight for a whole group from per-event hindsight switching.
   Compare with the [input support analysis](PHASE_C_HISTORY_EVIDENCE.md).
3. Keep all endpoints including failures. Extra starts in the [numerical
   control](PHASE_C_ORION_IDENTIFY.md) address local optimization. A start
   derived from a fit that saw an omitted outcome is diagnostic only.
   Lower error on the same events after an extra term is evidence for a
   representational opportunity. It cannot prove inadequacy of every
   function or coefficient vector available earlier.
4. Repeat on different language for the same numerical data. Check the
   unchanged algorithm on a separate signed oscillatory system. These
   development controls assess transfer, not independent replication.

## Model space

For a signed single-input, single-output contract requiring nonlinear
feedback, common hidden preparation and a measured start, first run the
existing bounded activation and lagged inhibition constructor. Use the
[stable fit](PHASE_C_ORION_CYCLES.md), including its numerical orientation
and decay rule. The design may reuse a verified checkpoint of this exact
computation on exactly those fitting rows. Reusing a larger fit or an
omitted trajectory is prohibited. Constant input intervals may supply
oscillation evidence when whole constant trajectories are unavailable.
Preserve the earlier graph as a control. The ablation specifically studies
revision of one compatible family, and leaves other public routes in place.

Let \(M=s m,\ Q=(\tanh(su)-M)/2\). The four factors \(M,Q,x,v\) are bounded
by one. Enumerate distinct monomials of total degree one through three.
A candidate adds its own fitted coefficient times a monomial to one sum
\(E\) at one of five positions.

* Change the input tracking rate or the common internal speed by the factor
  \(\exp(\log(2)\tanh(E))\), independently for the two positions.
* Add to the argument of the activation nonlinearity or add a recovery
  flux \(E(1-v^2)\). Omit the four monomials \(x,v,Q,MQ\) at these two
  positions to retain the original linear couplings and avoid duplicating
  the existing transient terms.
* Add to the argument of the bounded production law. Only products of
  degree two or three without \(Q\) are admitted here.

The resulting grammar has 144 possible individual additions. All zero
coefficients reproduce the parent. All coefficients are shared and each
new one lies in \([-3,3]\). No new hidden initial condition is fitted.
The original inward boundary conditions for \(M,x,v\) are preserved. The
memory and speed multipliers stay between 1/2 and 2, the added recovery
flux vanishes on the two faces and the output has bounded production
and positive decay. This suffices for unique finite solutions with bounded
continuous inputs. It does not guarantee a particular steady state or
period. Check whether the required pathways actually affect the result.

## Search protocol

Use six rounds of two nonlinear trials per arm with up to 180 distinct
objective evaluations per trial and the same solver and initial graph.
Retain the lowest eligible whole-training loss including the incumbent.

* **Refit only.** Continue the incumbent and use a reproducible perturbed
  start each round with no added term.
* **Broad immediately.** Consider every feasible remaining term from the
  first round.
* **Expand in stages.** Start with degree one, admit degree two in round
  three and degree three in round five. Advance sooner when the current
  tier is exhausted. The final grammar is the same.

A revision adds at most one term per round. Refit the enabled parameters
jointly, retaining the decay pin where identified. Each term begins at
zero. Skip identical trials at an unchanged incumbent. Include finer-grid
replay and an independent integration audit. Account for ranking work,
accepted edits, actual nonlinear calls and solver failures separately.
Equal caps do not imply equal CPU costs. One path per arm is exploratory.
Do not infer superiority of an arbitrary pipeline from this nested comparison.

## What can be guaranteed during ranking?

Compute the derivatives of the complete discrete forecast on the fitting
events at the incumbent. For a proposed term use the residual \(r\), current
Jacobian \(J\) and additional column \(z\). Rank by a local regularized
least-squares objective
\[
 \min_{(d,c)\in B}\|r+Jd+zc\|^2+\lambda(\|d\|^2+c^2).
\]
Use a fixed normalization and a box within the coefficient domain. Drop
the old box to get a lower bound by projection. The best feasible score
of the current second contender is an upper bound on the second-best
local loss. A larger lower bound on a remaining edit disqualifies it
from the first two. A supporting hyperplane of the convex objective at
any feasible step supplies an independent lower bound. Combining these
checks can bound the selection error of the local list, even with finite
optimization tolerances. Record the numerical gaps. This argument is for
the linearized ranking only. A poor local derivative cannot rule out a
nonlinear equation. Actual promotion requires complete ODE integration.

The aim in practice is a broad, efficient shortlist followed by a fit on
all available training events and evaluation on separate data. Accuracy
under artificial removal of useful information is a research diagnostic.
