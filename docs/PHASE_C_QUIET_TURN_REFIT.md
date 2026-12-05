# Fitting quiet events and reversals in the same memory equation

**The refit recovered the quiet-event behavior and reproduced all four required signed changes. The scalar parent remained the selected forecast.** One joint fit was eligible for selection, compared with zero turn-only fits in the previous experiment. It predicted the time of both extrema on the difficult selection event and missed their magnitudes and the late recovery. [Equations, trajectories, residuals and event-level checks](../output/quiet-turn-memory-training-v1/cstr-hard/REPORT.html)

The follow-up used that four-event contradiction to nominate three minimal nonlinear terms. It compared their fitted predictions on the same interventions and rotated the training panels to check the selection decision. [Nonlinear forcing experiment](PHASE_C_WITNESS_NONLINEAR_FORCING.md)

## CSTR results

The feed-temperature lag comparison uses the same parent, driver, and rate pair before and after refitting. Counts are passed/applicable trajectory features. NMSE is the mean of equally weighted whole-event scores within each training panel.

| Equation | Fitting checks · NMSE | Selection checks · NMSE | Confirmation checks · NMSE |
|---|---:|---:|---:|
| Retained scalar | 35/45 · 0.03228 | 24/24 · 0.01731 | 26/26 · 0.00409 |
| Feed-temperature lag, turns protected | 40/45 · 0.02528 | 21/24 · 0.02936 | 26/26 · 0.00860 |
| Same lag, quiet level and turns protected | 41/45 · 0.02528 | 21/24 · 0.02935 | 26/26 · 0.00860 |

On fitting event `train_000` the previous forecast range was 0.624413 K. The refitted range was 0.62240289239611 K, within the 0.622402892396393 K threshold. Its largest pointwise error was 0.44427 K. Fitting NMSE changed from 0.0252812632 to 0.0252812660. All four signed changes on `train_014` still passed. The joint fit also preserved all fitting features the parent had passed.

On selection event `train_013`, the observed and predicted valleys occurred at 5.2 and the peaks at 25.2 in the public time coordinates. The model put the valley at **362.77 K** against **364.30 K** observed. Its total excursion was **5.56 K** against **4.48 K**. Its late temperature change was **−1.72 K** against **−2.97 K**. The quiet refit fixed a specific threshold crossing but altered the two models' plotted forecasts by at most 0.00206 K. The previous parent continues to be a fallback with unresolved fitting features and mechanism interpretation.

## Which earlier checks earned their place?

| Decision | Result on the registered grid |
|---|---|
| Apply the earlier turn-direction obstruction before fitting | Skipped 96/288 rate pairs across two concentration-driven equations. This obstruction applies at any coefficient values for those equations. |
| Reuse a previously checked optimum | Ten turn-only vectors already satisfied the added inequalities. The same objective and the smaller feasible set justify reusing their conditional optimality result at solver tolerance. |
| Refit the remaining pairs | 182 new fixed-rate fits. Including reused optima, 71 vectors passed the joint replay. The floating-point feasibility problem reported 83 pairs infeasible at their fixed rates. Another 38 were numerically unresolved. |
| Try an equivalent formulation when the primary optimizer has difficulty | 62 numerical fallbacks yielded 21 further verified vectors and 3 further fixed-rate infeasibility reports. The other 38 stayed unresolved. This spends extra linear solves within a rate pair. |
| Remove vectors that already cannot be promoted before spending on selection | Of 71 verified vectors, 37 belonged to a comparison-only parent, 27 exceeded fitting NMSE, and six lost a previously passing feature. Only one needed the four selection forecasts. An exhaustive audit spent 280 more forecasts on the other 70 and recovered exactly the same decision and qualifying sets. |

Four additional selection-event forecasts reconstructed the archived diagnostic. Confirmation scores were computed for three distinct vectors after the choice. The 38 unresolved fits and unsampled rates limit conclusions about this family. Alien-device-hard supplied no eligible parent for this experiment and produced zero fits. [Alien-device record](../output/quiet-turn-memory-training-v1/alien-hard/REPORT.html)

## Question and protocol

Can the same equation reproduce a measured rise and fall while retaining a nearly constant response that its scalar parent already predicts? The [previous comparison](PHASE_C_MEMORY_SHAPE_SHORTLIST.md) found a feed-temperature memory whose forecast range on a quiet fitting event missed the limit by 0.00201 K. This experiment changes how the coefficients are fitted. It preserves the equations, rate grid, shared hidden initialization, fitting loss, error tolerances, promotion criteria and earlier qualifying models. The scalar parents and prior comparison were already fixed using the earlier training decisions. For this refit, only fitting-event measurements enter the new constraints or coefficients. All event panels come from public training data. These are development events previously reviewed during method design.

The input to the algorithm is a registered scalar parent, its single-lag extension, and the observed fitting trajectories. The data determine which events get constraints. The implementation takes target and driver names from the public packet and requires no proposer calls. This experiment supports one observed target with a specific affine single-lag equation class and sixteen public training events.

1. Split the events exactly as in the earlier run: eight for fitting, four for selecting models, and four for confirming the recorded choice. Identify the fitting events on which the parent passed the existing quiet-level check. Recover the required directions and minimum magnitudes of changes during holds of all supplied inputs.
2. Consider the same parent/driver combinations and rate pairs. Apply the earlier all-coefficients contradiction for a driver that stays constant across holds requiring opposing turns. Reuse a turn-only optimum when its original unpadded optimality check passed and forecasts from its coefficients satisfy all the new constraints. A previously feasible padded vector remains available as a fallback candidate.
3. At every other pair of rates, minimize the original, equally event-weighted squared forecast error with both sets of linear inequalities. Replay the original differential equations and check all the quiet and turn conditions. Record numerical failures, infeasible floating-point problems at individual rate pairs, and whole-family exclusions separately.
4. Use the previous fitting-event exclusion rule to avoid selection forecasts for comparison-only models, vectors over the NMSE ceiling, and vectors that lost any already-passing parent feature. Score every remaining vector on all four selection events by the original strict/protected promotion rule. Retain the earlier eligible controls. Seal the decision. As an audit, also score every other verified vector on selection and compare the complete sets of qualifiers. Compute confirmation forecasts afterward.

### How the original ODE supplies linear constraints at fixed rates

Fix target feedback and memory decay. At every fitting sample of event \(e\), the original ODE rollout can then be written as \(p_{ei}=b_{ei}+h_{ei}^{T}x\), where \(x\) contains the remaining shared coefficients and the shared latent initial. Write \(y_{ei}\) for the measured target. On a quiet fitting event the prior criterion requires both a maximum pointwise error and a bound on the forecast range. With the original threshold \(\epsilon\), impose

\[
y_{ei}-\epsilon\le p_{ei}\le y_{ei}+\epsilon,
\qquad L_e\le p_{ei}\le L_e+\epsilon
\quad\text{for all }i.
\]

Such an \(L_e\) exists exactly when \(\max_i p_{ei}-\min_i p_{ei}\le\epsilon\). The auxiliary level serves only to encode the inequalities. It adds no ODE state or fitted initialization. A required increase or decrease is another linear inequality on two samples of the same forecast. These constraints hold at the registered observation times. The original-equation replay tests each endpoint at full precision.

If the numerical optimizer cannot verify a solution, a bounded fallback solves the equivalent problem by adding violated sample inequalities. A verified minimum of a relaxed convex problem that satisfies all the original inequalities is also a minimum of the full problem at those rates, to solver tolerance. A small inward margin can produce a feasible endpoint when numerical replay fails at a boundary. Such an endpoint has only a feasibility claim for the original problem. Neither the equations outside this class nor the unsampled continuous rate values are covered.

## What the fitting data say about the next equation

An independent audit applied an [earlier affine superposition check](PHASE_C_DIRECTIONAL_FAMILY_RETEST.md) to complete forcing histories. It enumerated all 154 subsets of two, three, or four of the eight fitting events on their identical observation grid. It looked for weights that sum to zero and exactly cancel every supplied input at every knot and the initial observed target. Under the public interpolation rule this cancels the input combination at intermediate times as well. The four events in the CSTR witness have identical observed initial arguments and a common hidden preparation. Feed concentration is constant at the same level in all four. The events vary neither temperature input (000), feed temperature alone (006), jacket-feed temperature alone (010), and both together (014). A nonlinear function of feed concentration alone would also cancel in this comparison.

For a shared affine ODE with additive forcing and an affine output, its predicted temperatures must obey the same relation. This holds for any number of linearly coupled latent states, positive or negative weights, and all admissible shared coefficients. The exact weights for these stored inputs imply, to the precision shown,

\[
\widehat T_{014}(t) \simeq \widehat T_{000}(t)-0.7\widehat T_{006}(t)+0.7\widehat T_{010}(t).
\]

At time **25.7**, the measured temperatures violate the exact relation by **1.35078 K**. If all four prediction errors were bounded by \(e\), the absolute discrepancy would be at most \(e\sum_j|w_j|\). Thus **at least one of the four predictions must miss by 0.39729 K or more**, even if more linear memory states are added. The search used exact rational representations of the recorded numbers. A noisy experiment would require uncertainty bounds on both input histories and measurements. The CSTR lower bound is smaller than its 0.62240 K quiet tolerance and concerns a different metric from average NMSE. It supports trying a nonlinear family; it cannot disqualify the scalar forecast under the current gate or identify a particular nonlinear term. The separate alien-device fitting panel also contains a relation, with a 4.45150-unit lower bound, independent of the lack of a fitted parent. [CSTR witness](../output/quiet-turn-memory-training-v1/cstr-hard/superposition/summary.json) · [Alien-device witness](../output/quiet-turn-memory-training-v1/alien-hard/superposition/summary.json)

**Next comparison.** The joint CSTR fit still misses turn timing on three fitting events and late recovery on `train_010`. Use these fitting residuals and the superposition witness to register a small nonlinear alternative alongside the scalar and single-memory controls. Keep the previously passing quiet and turning checks. Use the same fitting budget and rotate whole training interventions for development before independent evaluation. The current reused selection and confirmation panels already informed method development.

### Reproduce

Use the three prior experiments' sealed training receipts and the same public packet.

~~~bash
task=cstr-hard
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
args=(--public "$packet" --source "output/memory-shape-shortlist-training-v1/$task" --previous "output/turn-constrained-memory-training-v1/$task" --upstream "output/automatic-memory-training-v1/$task" --root "output/quiet-turn-memory-training-v1/$task")
.venv/bin/python -m scripts.run_quiet_turn_memory "${args[@]}" --report
.venv/bin/python -m scripts.run_quiet_turn_memory "${args[@]}" --replay
~~~

The separate fitting-only certificate can be regenerated with:

~~~bash
.venv/bin/python -m scripts.audit_training_superposition --public "$packet" --root "output/quiet-turn-memory-training-v1/$task/superposition"
~~~

Each parent/driver fit has an immutable checkpoint. Replay requires these saved coefficients and recomputes the decisions and forecasts without optimization.
