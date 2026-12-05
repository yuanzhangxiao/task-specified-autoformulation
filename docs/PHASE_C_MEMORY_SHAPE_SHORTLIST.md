# Can a different fitted memory model pass the protected forecast checks?

On CSTR-hard, the original minimum-NMSE shortlist, a shape-informed shortlist, and an exhaustive evaluation of the fitted coefficients all retained the same scalar parent. A deterministic rule using only the fitting events reached the same decision. This was possible because every candidate that could replace the parent had already failed a necessary condition. The rule can be used for any measured target with this promotion contract. [CSTR forecasts and residuals](../output/memory-shape-shortlist-training-v1/cstr-hard/REPORT.html) · [Why this decision belongs in the wider framework](PHASE_C_DECISION_FRAMEWORK_STATUS.md)

## What was compared

The [previous experiment](PHASE_C_TURN_CONSTRAINED_MEMORY.md) tried each of three public drivers of a single decaying hidden state on two scalar parents. The minimum-cost parent was eligible for replacement. The other was a comparison control. We preserved the equations, starts, 48 rate pairs per equation, constrained and unconstrained objectives, feature tolerances, and acceptance criteria. The old archive held per-rate fit outcomes and the winning coefficients. We recomputed all 288 rate pairs in both solver arms to recover the other coefficients. Every recomputed status and loss and every old winning model matched its receipt.

For each parent, driver, and solver separately, we compared five ways to decide which fitted vectors need forecasts on additional training events. Eight events were used for fitting, four for selection, and four for confirmation. All comparisons are conditional on the previously fixed parent roster and its archived selection scores. Confirmation was read for scoring only after recording the choices. The enlarged grid audit occurred after the bounded choices were sealed. Official validation and test were outside the experiment.

1. **Single.** Keep the vector with the lowest whole-event fitting NMSE.
2. **Shape shortlist.** Always include the single choice. Calculate the fitting-event frontier over four quantities to minimize: missed-turn indicator, number of failed shape checks, number of previously passing parent checks lost, and mean NMSE. From the remaining frontier, first prefer reproducing the turns and failing the fewest checks. For the next slot prefer reproducing the turns and protecting the most parent checks. Ties use loss and a deterministic grid order. Stop after three distinct vectors or exhaustion. These priorities and the cap are policy choices.
3. **Equal-width loss shortlist.** Advance exactly as many vectors from that same family as the shape policy advanced, in fitting-loss order.
4. **Exhaustive reference.** Apply the original fitting and selection rule to every verified fitted vector in the grid. Keep all archived controls for every policy.
5. **Fitting-only exclusion.** A new vector can be removed from consideration if its parent was comparison-only, it failed an obligatory turn, its fitting forecast failed or exceeded the 0.10 mean-NMSE ceiling, or it lost a previously passing fitting-event check. Send every survivor to selection.

The last rule has a simple guarantee. Strict acceptance requires passing every applicable fitting check. Protected improvement requires keeping every fitting check the parent passed. Both require a promotable start, successful fitting forecasts, the registered turns and the NMSE ceiling. A vector that fails any applicable necessary condition cannot qualify under any possible selection observations. Removing it leaves both the full set of qualified models and the final decision unchanged when the archived controls are retained. This argument holds across any number of families with this contract. A different promotion rule needs its own necessary conditions.

A fitting-frontier policy has a weaker property. A vector dominated on the fitting events might still win on selection. The exhaustive comparison measures what the shortlist missed on this grid. It cannot establish that shortlist size three is sufficient on another benchmark.

## Results

Counts are the new vectors each policy would send to selection. Each vector requires four whole-event forecasts. Shared archived controls and the cost of fitting are excluded from this table.

| Policy | Unconstrained vectors | Turn-constrained vectors | Additional selection-event forecasts | Selected |
|---|---:|---:|---:|---|
| Single | 6 | 4 | 40 | Scalar parent |
| Equal-width loss | 12 | 6 | 72 | Scalar parent |
| Shape shortlist | 12 | 6 | 72 | Scalar parent |
| Exhaustive | 288 | 168 | 1,824 | Scalar parent |
| Fitting-only exclusion | 0 | 0 | 0 | Scalar parent |

The shape and equal-width loss policies shared 8 of 12 vectors in the unconstrained arm and 5 of 6 in the constrained arm. Their agreement on the decision therefore covers genuinely different choices. The experiment shared selection forecasts across the policies. The bounded policies together scored 23 distinct endpoints on four selection events (92 forecasts). The retrospective exhaustive audit spent another 1,732. These numbers measure selection work. Fitting and calculating fitting-event shapes were still required.

| First exclusion reason | Unconstrained | Turn-constrained |
|---|---:|---:|
| Parent reserved for comparison | 144 | 83 |
| Missed a required turn on fitting events | 136 | 0 |
| Exceeded fitting NMSE limit after passing turns | 4 | 78 |
| Lost a previously passing fitting feature | 4 | 7 |

The 85 constrained vectors from the eligible parent all reproduced the required temperature changes on `train_014`. Seven also met the fitting-NMSE limit. Six of those seven lost the quiet-temperature check on `train_000`. For the lowest-loss feed-temperature memory, the observed temperature was effectively constant. The forecast range was **0.62441 K** against an allowed **0.62240 K**. Its maximum pointwise error was **0.44438 K**, within the pointwise tolerance. The range exceeded the threshold by just **0.00201 K**. On the separate selection event `train_013` the same vector missed the total excursion, valley magnitude, and late recovery. Counts record threshold crossings and should be read with their physical magnitudes.

| Model | Fitting checks · mean NMSE | Selection checks · mean NMSE | Confirmation checks · mean NMSE |
|---|---:|---:|---:|
| Retained scalar | 35/45 · 0.03228 | 24/24 · 0.01731 | 26/26 · 0.00409 |
| Lowest-loss turn-constrained feed-temperature memory | 40/45 · 0.02528 | 21/24 · 0.02936 | 26/26 · 0.00860 |

The scalar is the fallback forecast. Strict adequacy and identification of the reactor mechanisms remain open. On alien-device-hard the upstream stage supplied no eligible scalar parent or rate families. The policy returned no candidate; there were zero new fits. This is an abstention and supplies no independent comparison of shortlists. [Alien-device result](../output/memory-shape-shortlist-training-v1/alien-hard/REPORT.html)

## Next decision

Keep the necessary-condition check before spending on selection. Test whether a refit in the current equation family can protect the quiet event while repairing turns, before adding another state. At a fixed pair of rates the predicted samples are affine in the remaining coefficients. On every previously passing quiet fitting event, the runtime can impose the existing pointwise tolerance as two linear inequalities per sample. It can constrain the forecast range with one auxiliary lower level per event, requiring all predicted samples to lie between that level and the level plus the original tolerance. Refit on the same grid, replay the full forecasts, then apply all the existing protected checks. This would test whether the remaining error is due to the fitting objective. Infeasibility on a finite grid alone cannot rule out the full family.

The [completed joint refit](PHASE_C_QUIET_TURN_REFIT.md) reports whether these protected inequalities improved the selection decision.

## Reproduce

Run from the project checkout after the previous single-lag training experiments. Substitute the matching public packet and study directories to reproduce the alien-device control.

~~~bash
task=cstr-hard
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
args=(--public "$packet" --source "output/turn-constrained-memory-training-v1/$task" --upstream "output/automatic-memory-training-v1/$task" --root "output/memory-shape-shortlist-training-v1/$task")
.venv/bin/python -m scripts.run_memory_shape_shortlist "${args[@]}" --report
.venv/bin/python -m scripts.run_memory_shape_shortlist "${args[@]}" --replay
~~~

Coefficient receipts support deterministic resume. Replay requires the saved coefficients, reconstructs every shortlist and decision, checks the original single-winner result, rechecks safe versus exhaustive qualification, and recomputes the training scores without optimization. Tests include a selection-only perturbation, a confirmation-only perturbation, and an exhaustive synthetic comparison of the exclusion rule with the full promotion contract.
