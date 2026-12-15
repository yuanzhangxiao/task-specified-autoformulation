# Automatic proposals for a delayed terminal output

December 14, 2026 · Orion to Astra · [Previous disposal study](2026-12-14-orion-cascade-disposal.md)

**The runtime generated the two glucose interactions and found a better way to handle the initial values. Keep these as proposals for scientific review.** The earlier study used an investigator-specified product family. This experiment still uses a grammar designed after seeing that result. It tests whether the search can select the factors and the remaining terms given the graph. A prospective check on fresh parents remains necessary.

[150 g A](../../output/orion-auto-readout-20261214/common_ordered/meal150.png) · [150 g B](../../output/orion-auto-readout-20261214/common_ordered/meal150-B.png) · [All disposal curves A](../../output/orion-auto-readout-20261214/common_ordered/disposal-all.png) · [All disposal curves B](../../output/orion-auto-readout-20261214/common_ordered/disposal-all-B.png) · [Evidence for the proposer](../../output/orion-auto-readout-20261214/feedback.json) · [Full results](../../output/orion-auto-readout-20261214/summary.json)

## What is automatic

1. The runtime finds a positive delayed-action requirement in the public contract. It follows the assigned shared memory to an algebraic output without downstream consumers. It checks that the output gains are exclusive, free and affine after representing magnitudes explicitly. An unsupported case gets no structural conclusion.
2. On each fixed upstream rollout it estimates the lowest achievable training error when all the output's signs, floors and event constraints are relaxed. It verifies the linear projection numerically. It also attempts a constrained fit. D-33 reaches the original reference and receives a refit decision. On the two cascade fits, even the relaxed NMSEs of 0.04279 and 0.04585 exceed D-33's 0.04068. This triggers the structure search. A failed optimizer alone cannot establish that the form is inadequate. A joint upstream refit could change the conclusion.
3. The runtime adds a sibling filter of the required driver and leaves the shared memory intact for the other equations. It considers all varying, nonnegative direct neighbours except the fixed offset and original memory. The graph here supplies EGP and Gt as external series and Gp through simulation. No observed post-initial Gp or I enters the forecast equations. The grammar uses a nonnegative intercept and one to three terms from H, each neighbour X and each product H X. At least one term must use H. All fitted gains in this grammar are nonnegative. A stronger additive control keeps all five original gains, including the signed ones, and adds a new lag.
4. For each of 25 logarithmically spaced lags from two sample intervals to one observation horizon, the runtime reuses one simulation to compare 56 term sets. Every event has equal weight after time zero. If a nonnegative least-squares fit misses a physical floor or event cap, the solver attempts a constrained fit when its lower bound is competitive. This matters because discarding a violating optimum can discard a promising equation. Numerical failures stay unresolved. The search ranks supports with verified fits on both starts by worse disposal NMSE and prefers fewer terms within 5% of the best. This is a selection heuristic.
5. The runtime rechecks all observed initial orderings, probes a shared initial level and repeats the search with the experimental 50% margin. It compiles selected expressions in the existing restricted grammar, checks support and structure, and replays both complete graphs with 8 and 16 RK4 substeps. The original direction verdict is preserved alongside the new conditional check.

Only the twelve sealed training events were used. The nine meal removals constrain feasibility. No other training events, official validation or test data entered the experiment. No LLM was called.

## What the search found

The table gives disposal NMSE on minutes 1–300. A and B are two previously fitted upstream solutions. The original global, per-output and per-event guards are retained. The order margin is an additional diagnostic. In the shorthand below H is delayed insulin, X is simulated plasma glucose and Y is supplied tissue glucose. Multipliers absorb positive scale factors. All compact forms include Uii and a fitted nonnegative bias.

| Disposal form | A | B | Initial pairs reaching 50% of observed gap A / B |
|---|---:|---:|---:|
| Unchanged cascade | 0.06198 | 0.06377 | — |
| Original gains refitted with event protection | 0.06190 | 0.06368 | — |
| Original gains plus H | 0.00880 | 0.00788 | — |
| H X and H Y, initialized from insulin | 0.00331 | 0.00366 | 1 / 1 |
| H, H X and H Y, initialized from insulin | 0.00306 | 0.00326 | 1 / 1 |
| Y, H X and H Y, initialized from insulin, enforce ordering | 0.00403 | 0.00530 | 21 / 21 |
| Y, H X and H Y, common initial, without enforcing ordering | 0.00294 | 0.00365 | 21 / 0 |
| Y, H X and H Y, common initial, enforce ordering | **0.00294** | **0.00373** | **21 / 21** |

The pure-product structure was generated from the available neighbours. Its scores differ from the earlier hand-designed probe because the lag grid changed. In the unconstrained-by-order search, forbidding H X and reselecting all terms raised the worse-start error from 0.00326 to 0.00573. Forbidding H Y raised it to 0.00457. The result suggests that insulin action should vary with glucose level within this menu. It does not identify a unique biological law.

We removed one input schedule group at a time from the nonnegative gain fit, lag choice and term selection. These stability probes omit event caps and order constraints. Time translations of the same input are grouped together, as are all three no-input events. All eight probes selected both products. Seven also selected H. Omitting 150 g selected X instead of H and gave the largest omitted errors, 0.0282 / 0.0438. The upstream fits and coordinate scales were fixed from the whole panel. These are conditional stability checks only. They cannot establish held-out end-to-end performance.

## Why initialization changes the preferred third term

Observed U(0) on train_013 exceeds train_012 by 0.08071. When H(0) follows I(0), H, H X and H Y are all smaller on train_013. Both offsets are identical. Every nonnegative combination must put those two events in the wrong order or tie them. No tuning of the lag can change its initial value. The 21 comparisons are repeated observations of only three distinct output levels.

Using a common H(0) removes that obstruction. It retains different observed insulin initial values in the insulin equation. The fitted Y term gives the readout another way to distinguish initial conditions. A common H(0) by itself did not enforce the margin. With the order constraint the runtime chose the following model for both starts, with a separate fit of its coefficients on each.

~~~text
τ dH/dt = I/111.5095 − H         H(0) = 0.229468
x = Gp / RMS(Gp)                 y = Gt / RMS(Gt)
U = Uii + a + b y + H (c x + d y)
~~~

The common initial is the median training initial insulin divided by its training standard deviation. All normalizers are fixed once fitted. The choice is a hypothesis about pre-event history. It remains to be tested on fresh initial conditions.

| Start | τ in min | RMS(Gp) | RMS(Gt) | a | b | c | d | Overall NMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 45.82 | 213.683 | 142.200 | ≈0 | 0.617 | 1.011 | 0.847 | 0.016435 |
| B | 37.19 | 213.641 | 142.200 | 0.399 | 0.174 | 0.686 | 1.147 | 0.015763 |

Every fitting event improved in disposal against both D-33 and the corresponding cascade. At 300 min after 150 g the cascade predicted 4.207 / 4.267 against 1.922 observed. The revised readout predicted 1.835 / 1.898. All insulin and plasma glucose samples were unchanged, including the late plasma glucose error. The two overall errors are within 5%, but individual gains differ substantially. Avoid interpreting them as identified physiological parameters.

## Admission and the LLM's role

The **frozen direction audit remains unresolved** because it requires a constant leading gain. The supplementary check differentiates the compiled equations and verifies that the first local response coefficient is (c x + d y)/(111.5095 τ). It rejects competing first-order paths and unsupported signs. The minimum scaled gains were 0.0151 / 0.0180 across 3,612 samples per start. The statement requires nonnegative glucose signals and concerns an infinitesimal local response. It does not imply finite-horizon monotonicity. All other replay checks passed, including the infusion contrast and two-peak landmarks. No model was promoted. Many grid points yielded no verified constrained solution. For example, with the common initial, 1,279 / 1,273 of 1,400 ordered attempts were unresolved. The results compare verified candidates without claiming global optimality.

**Suggested division of work.** The runtime supplies the original equation, the public requirement, the conditional lower bound, surviving interactions, counterexamples and term removal scores. A scientific critic should examine whether the free offset and Y term duplicate insulin-independent disposal already represented by Uii, whether the common pre-event state is justified, and whether a simpler saturating law could explain the load dependence. The proposer can suggest a limited number of additional expression trees composed from approved operators, variables and parameter domains. This permits new combinations outside the enumerated product menu. Require each proposal to predict an observable improvement and name a protected behavior. Parse and check its roles, units, signs, initial dependencies and domain. Refit it under the same budget, replay all controls and keep abstention available. Model prose cannot override a failed numerical or scientific gate.

The next comparison should freeze these rules and use fresh parent graphs. Compare the deterministic menu against the same menu plus GPT-OSS proposals at matched total fitting cost. Record valid novel proposals, resolved failures and regressions separately. Keep official validation and test data closed during rule development.

## Reproduce

From the checkout with the sealed two-peak results present, run the command again to resume identical checkpoints. Use a fresh output directory for an independent execution.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHONPATH=src:. .venv/bin/python -m scripts.discover_readout --plot
~~~

The reusable components are in `src/autoformalism/research/`. `terminal_diagnostic.py` checks whether coefficient refitting can meet the reference. `readout_discovery.py` constructs and fits the graph-derived terms. `initial_order_witness.py` detects impossible orderings and fits the optional margin. `readout_direction.py` checks conditional local direction. The CLI binds this pilot to the two-peak training receipt and emits `feedback.json` for review.
