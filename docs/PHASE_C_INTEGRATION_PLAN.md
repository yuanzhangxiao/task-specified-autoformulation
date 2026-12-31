# Proposal for the next repair trial

31 December 2026 · [Why these changes](PHASE_C_INTEGRATION_AUDIT.md) · [What already exists](PHASE_C_INTEGRATION_AUDIT_REGISTER.md)

**Decision requested before any new search.** Add a shared check of which input histories each output must distinguish, then isolate graph changes from numerical recovery. Keep the combined experimental policy available as the reference. This is a proposed design. No repair experiment or change to a freeze is implied by the audit.

The primary question is whether the program can identify **where information is missing** and repair that gap while preserving useful behavior. The secondary question is whether the optimizer can estimate a legal repair once the structure exists. A general score improvement alone does not answer either question.

## 1. Give each check a consumer

Start with a passive implementation on the exact previous training receipts. It must reproduce the historical choices when intervention is disabled. The check should emit an immutable record for each target and each stage.

| Record | Required contents |
| --- | --- |
| Scope | Data digest, split, roles, clock and interpolation, noise or deterministic error contract, legal initializers, reset and parameter sharing, target and structural identity |
| Observation | Comparable event groups, differing sets of sources, forced maximum miss, disjoint weighted floor, matched controls and uncertainty, with explicit insufficient evidence |
| Mechanism | Required, permitted and forbidden relations, complete ancestor sets, initialization dependencies, fitted activity, net cancellation and remaining ambiguity |
| Numerical state | Objective, starts, bounds, active constraints, best and alternate endpoints, call budget, grid agreement, stability, restart and loss spread |
| Decision | Stage, action, proposed location, evidence used, consumer, rejected alternatives, reason for no action, charged and reused work, before/after checks and final state |

Use four independent fields for public requirement coverage, empirical consistency, numerical qualification and forecast availability. A plausible approximation can remain available for prediction even with an explicit structural limitation. No numerical fallback earns scientific support. Retain diagnostics for every discarded candidate as well as the winner.

**Where to run it**

1. At intake, build target-specific constraints once for the training subset. Use only conditions the model can legally observe. Keep all timings, scales and witnesses local to the subset.
2. Before ranking, check **both** the positional and joint streams, including sketches, deduplicated graphs, initializer changes and any generated replacement. Share comparisons by visible-history set. Recheck any altered graph before assigning a slot.
3. After fitting, distinguish a missing declared path from a declared path that is inactive, cancelled or numerically unresolved. Refit or simplify the latter before requesting additional topology.
4. Before accepting a graph edit, term replacement, cut or blend, compare every previously protected binding and response success. Recompute histories on the actual realized model. No unreported regression into a structural contradiction.
5. On export, report every unresolved witness and its reason. Checks intended only for scientific assessment or attribution stay downstream of selection.

A regression test must follow each repaired integration from input to the decision it can change. Include a negative control where that decision must stay fixed. Tests of the helper in isolation do not establish integration.

## 2. Route according to the evidence

| Evidence under the current assumptions | First action | Avoid |
| --- | --- | --- |
| Full permitted histories, starts and preparation agree but targets disagree beyond tolerance | Flag an information or contract problem. Check noise, time origin, resets, observation and initial state policy. | Rewriting functions or adding arbitrary latents with identical initialization |
| Reduced histories agree, full histories differ and the clean discrepancy is real | Record a required information distinction. Generate legal ways for at least one distinguishing signal to reach the affected output. | A global driver-to-every-output rule |
| Several histories change together, none isolated | Retain the set-valued constraint. Admit rival explanations and request separating excitation if possible. | Declaring each source necessary or identifying an individual causal edge |
| A path exists but its current effect is weak or cancels | Recheck activity and scales. Challenge with a coefficient-only restart and a separate response objective. | Rejecting the entire graph from one point |
| Fit is numerically unstable or grids disagree | Re-evaluate the same coefficients with finer integration, then consider a bounded restart. | Interpreting a failed replay as a failed physical hypothesis |
| Information and numerics pass, but a repeated waveform or timing defect remains | Check local sensitivities, closed-loop correction and transfer across training groups. Then invite a library or LLM function if justified. | Treating an absent path as a missing nonlinear shape |
| An improvement misses a complexity hurdle or damages a protected measurement | Keep the incumbent and record the feasible challenger and exact veto. | Changing the hurdle after seeing one outcome |

A gap sufficient to disprove exact fit need not be large enough to matter for an approximate prediction. Use documented numerical or measurement error radii to decide whether a gap is genuine. Keep the earlier half-gap and 0.10 tests as **reported comparators**. Use magnitude, repeated support and opportunity cost for priority, separate from the truth of the contradiction. Never manufacture evidence by tightening a tolerance until a desired number of repairs appears.

### How to locate the missing dependency

For each matched pair and target that must differ, let $D$ be the set of allowed external histories or legal initialization sources that actually differ before the comparison. A compatible graph must provide access to **at least one member of each $D$**. An empty set means the present information contract fails. Remove redundant supersets, preserve the ambiguous groups, and use a bounded search for minimal source sets. The earlier [preproposal screen](../src/autoformalism/search/preproposal_screen.py) already supports this logic. For large input sets, checking a graph against the clauses requires no exhaustive subset enumeration. A truncated generator must report its limit.

For a missing source $u$ and affected target $y$, trace two sets on the declared graph.

* $S$ contains $u$ and any legal measured or hidden state reachable from it.
* $T$ contains $y$ and all measured or hidden states whose evolution can influence it.

With no path from $u$ to $y$, **every one-edge repair must start in $S$ and end in $T$**. To see this, take a simple path in the repaired graph. It uses the new edge once. Its prefix and suffix must have already existed. Conversely a proposed edge from $S$ to $T$ supplies reachability, subject to the model's allowed semantics. Reachability alone proves neither activity nor accuracy. This generalizes the current search, which starts at the external source itself. Feedback requires a reachability calculation with cycles, not an ordering by variable index.

For each unresolved source group, enumerate the following options when legal.

1. **Reuse a carrier.** Connect a state already downstream of the distinguishing signal to a permitted receiver. A measured state must be simulated in future events. Do not use its future observed curve as an input.
2. **Direct or modulated forcing.** Enter a target rate or an upstream rate. Compare an additive term against a term modulated by a current state or allowed driver when contrasts vary by operating condition.
3. **A new memory.** If the current forcing coincides after earlier differences and a simple direct term does poorly, offer a stable first-order state with common permitted preparation. A convenient template is $\dot z=\lambda(g(u)-z)$, $\lambda>0$, with a signed gain from $z$ to a legal receiver. Use training time scales and a nondegenerate initialization. A target that already stores history may suffice, so delayed behavior alone never proves an extra state necessary.
4. **Functional extension.** If a valid path is active and the defect is in its response, keep the existing invitation for a new function. Let the LLM propose a bounded mathematical form, and let the deterministic runtime choose legal arguments, fit and audit it. Record whether the family was eligible, requested, parsed, novel, useful and selected.

Apply restrictions to the **whole proposed graph**, including paths through other outputs, edges introduced by a shared process, and any route lost when capacity is full. Enforce explicit exclusions, role identity, required intermediates, conservation and domain restrictions before fitting when decidable. Distinguish a prohibition on a particular flow from a prohibition on an entire driver's influence. A latent with arbitrary sign convention has no grounded leg sign by default.

Rank by recoverable contrast error on independent training designs while protecting earlier achievements. A local screen can project a new sensitivity off the span of feasible existing parameter changes. Check total output and matched differences across the full interval. For a new two-leg relay, both gains at zero give zero first-order sensitivity. Use one normalized active input leg and a zero outgoing gain, or a finite bounded perturbation. Preserve a comparison across different mechanism classes even when local ranking is inconclusive. Do not sort unscored proposals as if they have perfect measured scores. Use only training-derived values to break ties or declare them unresolved.

Before fitting anything, verify that all unresolved clean witnesses have at least one legally considered carrier and receiver, or an explicit explanation of why the search cannot supply one. If every starting graph is structurally incomplete, allow a limited number as warm starts for repair. They cannot receive an unqualified exact-fit endorsement.

## 3. Restore the fitting controls selectively

Preserve the ordinary objective, domain and sign constraints, initialization rules, existing public bounds and exact time grid. Compare numerical improvements separately. None of them can recover information absent from the graph.

* **Recheck before replacing.** For eligible grid disagreement, replay the same parameter vector on a nested finer pair, keeping the existing maximum and RMS tolerances, domain checks and open-loop setup. An independent solver can confirm the result. Stop at a predeclared precision and work cap. Re-evaluate both comparison endpoints at the admitted precision and use the same precision at issuance. If disagreement persists, mark it unresolved. A changed endpoint is a separate refit.
* **Measure agreement.** Retain both native starts and the reason each failed. Record objective spread, active bounds, projected gradient, recent feasible progress, mesh sensitivity and whether the two fitted curves agree. Prefer bounded continuation for a productive capped fit and a distinct restart for a stall or disagreement. A cap or small gradient alone does not identify the right action.
* **Use one alternative objective.** On a distinct slot add the mean squared **whole matched-response residual** to the ordinary loss. For contrast $a,b$ the residual is $[(\hat y_a-\hat y_b)-(y_a-y_b)]/s_y$. Supply its Jacobian by differencing the corresponding trajectory Jacobians. Normalize within each input design, then average over distinct designs and affected outputs, with one unit of total weight for the auxiliary loss. Avoid counting all overlapping pairs as independent repetitions. A single rare design can justify preserving its measured response, never a claim of independent replication. Include absolute trajectories to limit common-mode drift. A later study can separate landmarks and per-event scaling.
* **Protect previous successes during optimization.** Use the original bounds on protected outputs and contrasts as local constraints where feasible. Validate with complete nonlinear replay. Reuse isolated parameter blocks only when the graph proves the other trajectories are invariant, and confirm invariance numerically. Hard final checks still apply.
* **Deduplicate numerical work.** Bind data, training subset, preprocessing, objective and weights, model and term order, start vector, admissible bounds, numerical method, precision and tolerances to the cache key. Reassess all data and policy guards when reusing a result. Report charged slots and physical computations separately.
* **Defer specialist solvers.** Avoid mixing profiled coefficients, shooting, new error models or a looser selection threshold into the first comparison. Add each only with an explicit eligibility predicate and its own paired control. Keep event normalization, weak-excitation risk and landmark coverage in the decision record from the beginning.

For noisy measurements, the equal-history proof operates on **means**, not individual observations. First test the design on synthetic iid, serially correlated, tied-input and hidden-preparation controls. Fix comparisons without inspecting the outcomes, or withhold independent training groups for confirmation. Spend an error budget across the planned claims. A [simultaneous interval test](PHASE_C_INTEGRATION_AUDIT.md#a-safeguard-for-a-graph-search-on-noisy-data) can cover all candidate graphs using a single protected set of eligible measurements. Use known contrast covariance or exchangeability under the stated null. If neither is justified, give a descriptive contrast and mark the statistical conclusion open. The existing clean discovery contract stays in force for the first trial.

## 4. Comparison to register before running

### Milestone A — compatibility and negative controls

Replay the unmodified baseline. The passive evidence record must preserve all numerical decisions in every assignment. Test at least these constructed cases before enabling any action.

| Control | Required behavior |
| --- | --- |
| Same current inputs with different prefixes | No forced equality based only on the final instant |
| Equal observable histories, different allowed starts | Keep separate unless initialization is proved identical |
| Equal full design, different exact readings | Information conflict, no named-edge diagnosis |
| Two indistinguishable external schedules | Require one of the two when justified, never insist on both or choose one by spelling |
| Existing carrier on another branch | Include the legal state bridge and simulate the carrier |
| Pure input delay versus an already dynamical output | Compare direct response and memory without presupposing which one generated the trace |
| Declared zero gain, cancelling terms, dormant two-leg relay | Separate activation problems from missing topology |
| A route to a forbidden target through another state | Reject the bypass as well as a direct illegal connection |
| One real contrast buried in many unchanging samples | Retain the witness even if the aggregate bound is small |
| New graph still ignores an earlier distinction | No scientific promotion without explicit accounting of that regression |
| Same point fails coarse integration and passes finer replay | Classify as a mesh question before changing equations |
| Relabeled channels, permuted events, repeated designs, changed units and resume | Same mapped evidence and decisions to declared numerical tolerance. Preserve unresolved ties. |

### Milestone B — local matched repair study

Use the three archived proposal repetitions on **all 48** fresh systems, each with its own public training subset. Preserve the exact same completed library parents and scientific commitments. Define the primary diagnostic subgroup by the old flags before new fits. The nine unresolved assignments appear as three system-level rows. Report the other original witnesses and the cases with no witness to detect damage. Do not load omitted outcomes, evaluations, other assignments' fitted coefficients or private system generators for ranking.

Use a factorial comparison on the eligible training cases.

| Arm | Candidate generation | Numerical policy |
| --- | --- | --- |
| Reference | Existing route and compact menu | Existing fit |
| Numerical | Existing menu | Bounded replay, then improved fitting on the same structures |
| Structural | Reachability-based carrier, receiver and memory choices | Existing fit |
| Joint | Same general graph policy as structural | Same improved fitting policy as numerical |

Lock the first proposals and starts of each menu **before** comparing optimizers. Run a separate fixed-menu analysis when later proposals depend on a previous fit. A difference between end-to-end policies with different adaptive menus cannot isolate a solver effect. Retain the unchanged parent for all arms. Include the old language and restart branches where eligible and reuse identical earlier requests. Reuse a numerical result only for a complete cache match.

Keep the same maximum of three routed starts and three compact starts per eligible job, each at most 108 objective calls and the inherited checkpoint cap. Debit any targeted refit to a slot. Include the nominal cap, actual distinct starts, calls, integration substeps, sensitivity evaluations, domain checks, replays, cache hits, CPU time and proposal cost. Equal slots do not ensure equal work. Report fine rechecks at additional cost as a separate sensitivity and a version matched on integration work. Predeclare that allowance, stopping rule and tie handling before running. No extra starts for a particular failure or identifier.

### Milestone C — move the decision upstream

If the local control is sound, compare the existing constructor with one that consumes the same requirements **before** either shortlist. Use the same public reading, four initial language requests in hybrid mode, fixed graph limits and up to 40 construction starts. Keep the unchanged upper limits of 20 scientific revision starts, seven deterministic function starts, three routed starts and three compact starts. The total is at most 73 nonlinear starts in that route, not a quota of 73 for every task. Keep the same per-stage criteria, LLM settings, protected anchors and forecast alternatives. Separately expose the effect of screening only versus screening with regeneration. Screen-only abstentions stay in the denominator.

Retain conditional LLM functions in the method. Reuse a response only when its entire request is identical. If the decision path changes the prompt, any new invitation belongs to the registered run, with a fresh cache identity and a recorded budget. Do not count a deterministic edit of a sketch as a new LLM request. Use the previously studied panels for debugging and matched development comparisons only. Lock a future prospective trial on unfamiliar systems after settling the design.

## 5. Score outcomes without moving the goalposts

For each original witness distinguish four levels.

1. **Information available.** A legal active path exists and the fixed equal-history obstruction is gone. Recompute every old and new witness. A change in the relative materiality threshold earns no credit.
2. **Response reproduced.** Separate sign, amplitude, time of the observed extreme, integrated contrast error and the whole matched waveform. Compare the measured and predicted differences. Report term-removal or route-ablation checks, retaining negative and ambiguous results. A nominal path or a tiny nonzero effect is insufficient.
3. **Eligible change.** The selected fit clears the existing numerical and scientific requirements, previous protected responses and intervals, companion-output and worst-event checks and the original complexity and improvement rule. Show viable but unpromoted approximations separately.
4. **Predictive transfer.** Only after forecasts are sealed in an authorized evaluation, compare paired error, severe outliers, numerical fallback use, coverage, edits and complexity. Training evidence alone cannot establish this level.

For the first repair report, give the number of previously contradicted fits attaining each level, the continuous error changes and all adverse changes. Before fitting, lock the response tolerance or report level two only as continuous errors. Never equate “path added” with “response fixed”. Show assignment counts alongside system counts and average repetitions **within** system before drawing comparisons. Show all failures including empty menus and unsupported cases. No result on three known systems can establish generalization.

### What would change the recommendation

* If the passive record changes a choice, stop and repair the instrumentation.
* If finer replay alone restores a candidate, attribute the issue to resolution and report its cost.
* If the numerical arm improves the same candidates, prioritize fitting. If the structural arm supplies new viable mechanisms under unchanged fitting, prioritize graph search. If only their combination works, report the interaction.
* If a response reappears but earlier achievements are lost, keep it as a documented challenger. Do not relax a veto after seeing the result.
* If the legal alternatives still fail, classify what remains unknown. Bounded failure does not establish that no adequate family exists.

## 6. Keep future versions auditable

For every promoted check require a short entry in the [register](PHASE_C_INTEGRATION_AUDIT_REGISTER.md) with prerequisites, exact invocation, returned evidence, action or disclosure, failure mode and one test that would fail if its caller stopped consuming it. Append per-run activation counts and rejection reasons to releases. Distinguish an unsupported scope, no informative design, a checked pass, a warning that was ignored and a decision changed by evidence. A source digest can detect drift. Only a decision-level comparison establishes whether an integration survived.
