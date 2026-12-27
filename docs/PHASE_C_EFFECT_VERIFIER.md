# Scientific verification of a fitted equation

A graph can answer whether the equations **contain a route**. To find out what that route **does in combination with other routes**, perturb the fitted equations. To find out **what happens to the output**, allow the measured states to respond. A scientific specification may ask any of these questions, sometimes in the same sentence.

This is a conditional check of a given realization. It cannot identify a biological substance, establish the truth of a specification or assign a posterior probability. A different realization can produce the same observations. See the [nine-system assessment](PHASE_C_EFFECT_VERIFIER_RESULTS.md) for an application and the [mechanism mathematics](PHASE_C_MECHANISM_EFFECTS_THEORY.md) for the sign certificates.

## What enters the check

Run `PYTHONPATH=src:. python -m scripts.effect_verifier.example` for a self-contained example without the research archives. It compares two formal readings on the same two-state equation and the same zero-input and unit-step preparations. Both readings require the internal route, opposition and a positive total response. Only the second makes exclusivity binding. The forecast stays identical while the second reading blocks endorsement.

The input to [the reusable interface](../scripts/effect_verifier/pipeline.py) is a typed public task, training schedules, a specification compiled before examining fits and a numerical pool. Each fitted candidate supplies equations in the supported process or observation grammar, a parameter vector including the preparation, the training loss and a clean numerical receipt. The output gives a finding and its evidence for each statement, any findings about optional hypotheses, a numerical reference, a forecast, a scientific decision and a separately identified alternative when available.

The language interface receives the public roles and one mechanism bullet at a time. Its 21 predicates distinguish direct, mediated, shared, cumulative, signed, exclusive and temporal requirements. The five public readings per bullet use one model with different seeds. They are correlated judgments. We require a legal complete response and an exact citation for the primary procedure. We count at most one vote per property per response, including logical consequences such as “every path is mediated” implying “a mediated path exists.” Three votes establish a binding claim or an explicit prohibition. Two votes for a binding role with no majority trigger review. The compiler also flags opposite instructions and missing coverage. A previously identified explicit exclusion cannot disappear silently. See the [prospective language plan](PHASE_C_EFFECT_VERIFIER_LANGUAGE.md) and [compiler](../scripts/effect_verifier/contract.py).

These two distinctions have different jobs.

| What a statement asks | Test |
|---|---|
| Structure or process | Active routes, prohibited bypasses, signed legs, shared consumption or other specified wiring |
| Internal action at fixed measured paths | Effect of prior displacement after the current signal has been restored |
| Response of the whole system | Change in a freely evolving observable, opposition or recovery on matched schedules |

| How the statement binds | Decision |
|---|---|
| Required | Demand evidence for the specified property. |
| Forbidden | A positive witness conflicts. Accept absence only with sufficient evidence, such as structural exclusion in the supported differential grammar. |
| Optional | Report its evidence separately. Its finding cannot affect endorsement or forecast ranking. |

The formal public inputs and pathway clauses always apply. An unsupported interpretation or an incompletely covered bullet withholds scientific endorsement. A concrete contradiction can still be reported in that case. An active forbidden bypass is an example.

## The three tests

**1. Structure.** Check formal requirements on edges that remain active at the fitted parameters. Retain declared edges when distinguishing structural absence from a weak or inactive signal. An input may reach an output through a hidden stage and also directly. For an exclusive requirement the latter is a conflict, even if the first route is active. For common consumption, a regulator that affects one rate does not establish that both substances are consumed by the same process. More specialized sufficient witnesses can leave valid alternatives unresolved.

In the [fitted process graph](../scripts/feedback_paths/fit.py), edge activity uses the maximum absolute partial derivative multiplied by the observed range of its source and divided by the larger of the destination range and \(10^{-8}\). It must reach \(10^{-7}\) with a resolved nonzero sign or a changing sign. A source held at one constant value throughout the entire training set cannot meet this criterion, even if the equation responds to hypothetical perturbations. A formal failure on the active graph is conditional on this convention.

**2. Controlled action.** Use measured differential states \(y\), external signals \(u\), hidden states \(z\) and \(w=(y,u)\). Consider

\[
\dot y=f(w,z),\qquad \dot z=g(w,z).
\]

Start each simulation from its original preparation. Follow the fitted reference trajectories. Hold the other measured paths fixed while raising coordinate \(j\) of \(w\) by an infinitesimal amount from the start. Differentiating the hidden ODE along the reference gives

\[
\dot E_j = g_z E_j+g_w e_j,\qquad E_j(0)=0 .
\]

The direct sensitivity of a rate is \(f_w e_j\). When the present signal is restored to its reference value, the hidden state retains the effect of its history. Its contribution to the rate is \(f_z E_j\). For a readout \(y=h(z,u)\), first substitute the readout into the hidden dynamics and use \(w=u\). In that case \(h_z E_j\) changes a **level**. There is no independently evolving measured coordinate to clamp.

With constant hidden derivatives \(D=g_z\), \(b=g_w e_j\) and \(c\) one row of \(f_z\), the impulse kernel is \(c\exp(Dt)b\). For \(n\) hidden coordinates, the scalar response vanishes identically precisely when \(cD^j b=0\) for every \(j=0,\ldots,n-1\). The exponential series and the Cayley–Hamilton theorem give this test even when several nonzero paths cancel. The first nonzero moment determines the initial sign, which may later change. A vanishing first variation in a nonlinear system does not exclude a higher-order effect.

A signed relay requests a path with that sign. It need not dominate other paths. For an applicable hidden-only relay, the verifier also asks for activity of the combined hidden contribution. A zero or unresolved response leaves that extra test unresolved. If a longer relay goes through another measured state, clamping it can sever the route. In that case this extra condition is skipped. A demand for a persistent net sign is a stronger requirement.

**3. Free response.** Increase an external signal by the same sustained infinitesimal amount, preserving preparation and allowing all states to evolve. Write \(Y,Z\) for sensitivities of measured and hidden states, and \(F\) for the measured sensitivity with the hidden trajectory forced to follow its unperturbed path. All three start at zero for differential states.

\[
\begin{aligned}
\dot Y&=f_yY+f_zZ+f_u e_j, & \dot Z&=g_yY+g_z Z+g_u e_j,\\
\dot F&=f_y F+f_u e_j .
\end{aligned}
\]

The internal contribution to the freely moving level is \(Y-F\). For a scalar output, \(F(Y-F)<0\) means that internal motion counteracts the response without that motion. It does not establish return toward baseline. If the specification asks for recovery, the runtime checks measured and predicted responses on matched training schedules, including drift and return while an input change persists. A driven internal route and a resolved internal contribution are also required. The [three analytic examples](../tests/test_effect_verifier_contrasts.py) demonstrate cancellation, a negative contribution with a positive level and sustained opposition without recovery.

## What is proved

An analytic sign certificate must establish activity in addition to a weak sign bound. For the numerical alternative, compare successive solver grids. An effect must exceed twice its local discretization discrepancy plus a floating-point floor of at least \(10^{-10}\). The scaled mesh discrepancy cannot exceed \(10^{-5}\). On the examined future grid, evidence in one direction without a resolved reversal can support that direction. The opposite direction alone can conflict. Mixed signs, numerical instability and a signal below resolution leave the directional check open. A disagreement between analytic and resolved sampled evidence triggers review. The analytic sensitivity in the comparison restricts intervention support to proofs while retaining the existing structural tests. It does not prove the entire physical model.

The response \(f_z E\) is invariant to an invertible smooth change of hidden coordinates independent of \(y,u\). Under Jacobian \(J\), the two factors transform to \(f_z J^{-1}\) and \(JE\). This cancellation need not hold for the sign of a single edge, or for a transformation that mixes a hidden and a measured state. A specified physical meaning or a domain such as a nonnegative amount constrains permissible changes of coordinates.

### Why the sign of a terminal edge can be misleading

For a diagonal matrix of signs \(S\) leaving the measured coordinates and inputs fixed, rewrite the entire system using the reflected coordinates, including the initial values. The chain rule multiplies each edge sign \(i\to j\) by \(S_i S_j\). Internal signs telescope along any path. A full loop keeps its sign. A returning segment starting at a hidden node \(k\) and ending at the measured quantity picks up \(S_k\). Treating that segment as an inhibitor can therefore depend on the definition of the coordinate.

The [diagnostic](../scripts/effect_verifier/orientation.py) gives the exact set of possible outcomes for **one returning-leg sign test** under arbitrary independent reflections of a designated set of unanchored axes. Group signed returning segments by their first hidden node. A matching fixed sign, or both signs in the same movable group, makes support unavoidable. Otherwise all movable groups can be oriented away from the requested sign simultaneously. This leaves a conflict if all signs are resolved, or an unresolved finding if some routes are inactive or mixed. Any movable group with a resolved sign can be oriented to supply a match. This takes linear time in the route evidence after path enumeration. Results for separate predicates cannot be optimized independently to obtain a joint conclusion.

We use only explicit signed coordinates in this sensitivity analysis. It does not authorize redefining a physical quantity to make a model pass. The comparison never changes a grade, adds a model to a pool or assumes a reflected realization must belong to the initial grammar.

## Selection

For each numerically admissible candidate \(i\) let \(L_i\) be its mean training NMSE. Define the band of a nonempty set \(A\) by

\[
m_A=\min_{i\in A} L_i,\qquad B(A)=\{i\in A:L_i\le m_A+\max(10^{-4},0.05m_A)\}.
\]

These tolerances are existing design choices. They are not confidence intervals. Let \(P\) be the numerical pool and \(S\) its subset with complete coverage, zero conflicts and zero unresolved binding findings. Prefer the existing parent if present among the finalists. Next minimize the model complexity tuple, then training loss, then the stable identifier. For process models the tuple counts hidden states, flows and a penalty for nonlinear operations and additional factors. Readouts use their [corresponding complexity tuple](../scripts/process_evidence/coordinates.py). Call this ordering \(T\).

```text
if P is empty
    return no numerical choice
r = first by T in B(P)
if S intersects B(P)
    choose the first by T in S intersect B(P) and endorse it
else
    return r as a forecast without endorsement
    if S is nonempty
        also report the first by T in B(S) as the scientific alternative
```

**Guarantee.** With a nonempty pool the returned primary forecast belongs to \(B(P)\), so even after replacing the reference its excess training loss over the optimum in that pool is at most \(\max(10^{-4},0.05m_P)\). Among passing in-band fits it is first in the stated order. If there is no such fit, partial scientific findings cannot displace the numerical reference. This follows immediately by the two branches of the selector. It gives no bound on future loss, missed families or a mistaken translation.

This differs from rejecting every conflict, minimizing unresolved findings globally and only then optimizing numerical accuracy. The latter could discard the numerical reference even when no fully supported alternative exists near the best training loss. We [computed this alternative](../scripts/effect_verifier/comparison.py) as a diagnostic with the same coverage safeguard.

## Implementation and complexity

[assess_pool](../scripts/effect_verifier/pipeline.py) uses the existing selector through [decide.select](../scripts/joint_construction/decide.py). It consumes a typed training pool without an archive identifier. The separate study adapter authenticates an older cohort and replays it with cached evidence. The comparison, review labels, example names and plotting code have no role in the scoring functions.

For \(k\) imposed directions and \(n_z\) hidden coordinates, the clamped sensitivity ODE adds \(k n_z\) scalar unknowns. For \(k_u\) external directions and \(n_y\) measured differential states the free and hidden-blocked equations add \(k_u(2n_y+n_z)\). They are propagated together. A dense step costs matrix products of order \(O(k n_z^2+k_u(n_y+n_z)^2)\) in addition to evaluating the model, derivatives, reading off the effects and optional certificates. Structured sparsity can reduce this. Enumerating all simple paths can still be exponential in graph size. After grading, finding the reference and supported choices takes linear scans for fixed-size ordering keys. The existing implementation also builds a scientific portfolio, including a pairwise frontier whose worst-case cost is quadratic in the number of fits for fixed-size evidence. The scientific tests are deliberately conservative for unsupported grammars and ambiguous public language.
