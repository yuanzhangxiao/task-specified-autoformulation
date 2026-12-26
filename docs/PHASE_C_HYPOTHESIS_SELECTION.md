# Selecting equations while preserving alternative mechanisms

This is a selection experiment on [fixed candidate rosters](PHASE_C_HYPOTHESIS_SELECTION_PLAN.md).
It takes existing fits as input. It can expose a missing hypothesis but cannot
synthesize a candidate outside that set.

## Input and output

The inputs are the public specification and channel roles, a roster of
eligible fitted equations with their training scores, and evidence computed
from their own fitting data. Each forecast request contains the permitted
drivers, the sampling schedule and the initial observations. Subsequent
observations of the target are withheld during prediction.

The output has three parts.

1. **A numerical prediction for every request.** If a selected system fails
   rollout checks, the existing fallback order applies. The reported error
   includes the fallback. A fallback cannot inherit a scientific finding
   about the system it replaced.
2. **A conclusion for each extracted requirement.** Mark a structural or
   behavioral check supported, conflicting or unresolved. Withhold an
   overall scientific endorsement when evidence is incomplete or opposed.
   Passing every extracted check need not mean that the original text was
   captured faithfully. A separate reader assesses that question.
3. **Alternative hypotheses.** Preserve one fit per distinct signed graph
   and evidence pattern, all slot IDs, and the error versus evidence
   frontier. Retained alternatives include contradicted models so a reader
   can inspect what was lost. Retention alone carries no scientific credit.

## Interpretation

Read the public text before seeing candidates. Channel aliases distinguish
the simulated outputs \(y\) and externally supplied quantities \(u\). For
each ordered pair with a distinct source and an output as its endpoint,
ask about the presence of a hidden intermediate, whether any bypass is
forbidden, direction of the mediated contribution, direct effects,
sustained compensation and resource-limited production. For each output
also ask whether it must influence itself through internal dynamics, the
sign of that loop and whether a removal process must consume a common stock.

Each question has a finite answer space, including silence. Three samples
of each checklist use the same registered LLM and document. A positive
claim needs at least two distinct seeds citing the same existing public
line. Repetition within a reply adds no vote. An exclusive route also
votes for existence. Two votes for existence cannot imply exclusivity.
We remove the weaker proposition when the stronger one is accepted.
Signed mediated paths and exclusivity are distinct tests. We expose
minority votes, unrepresented clauses and unusable readings. These are
three samples of one interpreter and do not give calibrated probabilities.

The inherited formal paths still determine which fits enter the roster.
This procedure tests additional interpretations. The names, independent
audit and individual scores of systems play no role in the checks or
selection. A new functional hypothesis or a new graph is beyond the scope
of this replay.

## Existence and necessity are different graph questions

For \(\dot x=f(x,u;\theta)\), let \(G\) contain the directed edges \(i\to j\)
whose net partial \(\partial f_j/\partial x_i\) or
\(\partial f_j/\partial u_i\) is active on the fitted trajectories.
Use the [same activity thresholds](PHASE_C_FEEDBACK_PATHS_METHOD.md) as
the fit. \(G^+\) contains the declared edges, including edges of uncertain
activity. Let \(Z\) be the internal states. For distinct public quantities
\(s,t\), let \(P_Z(s,t)\) be simple directed paths with an intermediate
in \(Z\). A path stops on first arrival at \(t\). A return
\(t\to z\to t\) describes feedback, never an upstream stage of the route
\(s\to t\).

| Proposition | Evidence needed |
|---|---|
| Some influence through internal dynamics | \(P_Z(s,t)\ne\varnothing\) in \(G\) |
| No bypass of internal dynamics | \(t\) is unreachable from \(s\) in \(G^+\setminus Z\) |
| Exclusive mediation | Both of the above |
| A positive or negative mediated contribution | Some path in \(P_Z(s,t)\) has the required product of edge signs |
| Negative hidden feedback | Some simple cycle from the output to itself through a hidden state has negative sign product |

**Cut criterion.** For a known graph and distinct endpoints outside \(Z\),
every source-to-target path uses \(Z\) and at least one such path exists
if and only if the target is reachable in \(G\) and unreachable in
\(G\setminus Z\). Indeed any surviving path is a bypass. Conversely any
bypass survives deletion. Reachability in the first graph excludes the
vacuous case of no effect at all. With uncertain activity, an active bypass
is a veto. A declared bypass with no active witness makes the claim
unresolved. Testing just the edge \(s\to t\) could miss a path through
another observed output.

**Dynamic interpretation.** Consider identical states at a time \(t_0\)
and an input perturbation. If \(\dot y\) has no instantaneous dependence
on the perturbed input then the two initial derivatives coincide. For
smooth dynamics and a step perturbation, a change passed through an
internal ODE must first change a state by order \(h\), hence changes
\(y(t_0+h)\) by at most order \(h^2\) locally. With a differentiable
ramp initially at zero the two orders increase by one. A nonzero direct
rate effect can instead give order \(h\) for a step or \(h^2\) for such
a ramp. These statements assume fixed initialization, smooth bounded
local derivatives and no jumps. A direct rate effect creates no jump
in the output itself. Cancellations or zero operating-point gains can
make a direct effect hard to detect in data.

A cut through all hidden states is a necessary structural condition for a
request that an entire influence go through an internal stage. It cannot
identify a named physical stage or a minimum waiting time. A source can
also have two physical effects, only one of which was meant to be delayed.
A graph-level veto on the entire source would then be too strong.
An explicit process label or a scientist's clarification would be
needed. No code infers a named identity from the spelling of a latent.

## Signs, shared processes and observed behavior

Direct effects use net partials, allowing opposing contributions to cancel.
An edge with changing sign cannot establish a fixed direction. Unknown
activity can leave the test unresolved. Changing the orientation of one
hidden coordinate changes the two adjacent signs but preserves the product
along a path between unchanged endpoints. More general transformations
of hidden coordinates can change the graph. Existence of one signed path
does not imply monotonicity of a closed-loop trajectory.

Two tests inspect a tied process shared across RHS expressions. A common
sink must bind the measured quantity and a hidden stock to the same
nonnegative removal rate. Resource-limited production looks for a
nonnegative product increasing in a source and a stock, which consumes
the stock and produces the target or an upstream state with a positive
route onward. The corresponding net signs must be active. Missing an
explicit binding is unresolved, since rescaling or changing coordinates
can conceal the same balance.

If the text asks for compensation during sustained forcing, replay only
the fitting schedules for that assignment. Use the first isolated
monotone change followed by two or more constant intervals spanning at
least a tenth of the horizon. Measure the extremum relative to the value
at onset and the remaining change immediately before release. Use only
observed excursions with a decrease in absolute deviation by the end.
Require the correct excursion direction and some return on each such
episode. A flat prediction gets no credit. Relative differences within
the square root of floating-point precision are treated as numerical
ties. No informative episode gives no decision. A direction check alone
cannot measure the adequacy of a response amplitude or timing.

## Decision rule and guarantee

For each admissible fit \(m\) compute the veto indicator \(b_m\), the
number \(c_m\) of conflicting checks, the number \(r_m\) unresolved and
the training NMSE \(L_m\). Apply the following rule separately to each
roster and fitting assignment.

~~~text
For each public requirement, compile quoted claims using role aliases.
For each eligible candidate, test those claims on its equations and fitting data.
Preserve the candidate ledger and representatives of distinct hypotheses.
Remove active violations of explicit bypass prohibitions.
If no option remains, withhold the scientific claim and keep the original forecast.
Otherwise find the minimum pair (conflicts, unresolved) in lexicographic order.
Let T be the set attaining that pair and let L* be the lowest training NMSE in T.
Keep fits in T with L <= L* + max(0.0001, 0.05 L*).
Retain an eligible parent in the band. Otherwise select the simplest fit,
  then the lowest training error, then the stable slot ID.
Release the graded hypotheses separately from predictions and fallbacks.
~~~

**Finite-roster guarantee.** If a non-vetoed fit satisfies every compiled
test, the protected choice satisfies them all. Otherwise, among
non-vetoed fits it attains the fewest conflicts, then the fewest
unresolved checks. In both cases its fitting loss is within
\(\max(10^{-4},0.05 L^*)\) of the best in that tier. This follows because
each restriction retains every minimizer of the current criterion before
the next one is applied. A vetoed equation cannot win a scientific
recommendation regardless of fit. An empty checklist supplies no credit.
The near-tie variant has the analogous guarantee on the original numerical
band. Any guarantee depends on correct compilation and correct evidence.
There is no upper bound on the gap to the best unconstrained fit or
on future forecast loss. Counting conflicts assumes each atomic check
counts once. The frontier exposes the tradeoffs that these counts hide.

### When no equation passes all checks

For each test \(j\), form the subset \(V_j\) of eligible fits that support
it and the larger subset \(C_j\) that avoids a conflict. Intersect the
\(V_j\) to find fully supported fits. If only the \(C_j\) intersection
survives, incomplete evidence accounts for at least part of the failure.
An empty intersection of the \(C_j\) means every eligible fit actively
conflicts with at least one requirement.

For either empty intersection, first check for an empty individual subset.
Otherwise, starting with every requirement, delete a requirement whenever
the intersection remains empty without it. The result is inclusion-minimal.
Once a condition was needed, removing other conditions can only enlarge
the intersection obtained by dropping that condition. It therefore remains
needed. The report gives a witness model for dropping each member of the
group. The witness satisfies the remaining members of that group, which
may be a proper subset of the document. We show one such group. Other
groups can coexist. A bit mask for each subset gives at most \(O(q^2)\)
mask intersections after forming the masks, each linear in the number
of words needed to represent \(K\) candidates.

This diagnostic considers all eligible fitted parameter points within a
single roster. It cannot exclude a graph under different parameters, an
unsearched family or the public specification itself. The implementation
lives in the reporting step and has no authority to change a selection.

**Complexity.** A cut test needs two graph traversals in
\(O(|V|+|E|)\). To show individual routes and their sign products this
implementation enumerates simple paths on the small bounded graphs.
If \(P\) is the number of simple path prefixes explored per query, the
edge-scanning search costs at most \(O(P(|E|+|V|))\) apart from sorting
outgoing neighbors. \(P\) can grow factorially. A signed-graph signature
compares all permutations of \(h\) hidden coordinates, at most two for
the new candidates. Given \(K\) fits and \(q\) graded tests, selection is
linear in \(K(q+1)\) apart from ordering IDs. The optional pairwise
error and evidence frontier costs \(O(K^2(q+1))\). These costs exclude
the LLM and any behavior simulations. There is no claim of a polynomial
algorithm for unrestricted signed graph search.

**Verification.** Separate tests compare the veto against iterative
reachability on 66,048 active directed graphs with one supplied input,
two measured states and one or two hidden coordinates. Self-edges are
omitted because they cannot change reachability. We also enumerate 19,683
assignments of absent, positive and negative edges on the one-hidden
case and check both signs against a permutation-based oracle. These
tests address graph logic, independently of textual interpretation.
