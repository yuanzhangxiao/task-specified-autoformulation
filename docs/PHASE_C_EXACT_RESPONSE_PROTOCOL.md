# Holding every other output fixed

19 December 2026 · Secondary training experiment following the [simultaneous response protocol](PHASE_C_CROSS_RESPONSE_PROTOCOL.md). Define this comparison before reading any new omitted-event scores. The original comparison is unchanged. The trigger was inspection of the existing development example. Better peak and RMS errors can coexist with a worse maximum error or a poorly timed later dip.

## Question

Can the fitter correct a response reversal while leaving **every sample** of every other output unchanged? Apply the original ranking and screen to every training complement. Keep all prior eligibility criteria. This experiment is conditional on the original trigger and preserves its abstentions and warnings.

1. Compare the selected model under the original protocol, the best qualifying model with exact pointwise preservation from the already generated proposals, and a stricter refit on the original graph. Give the new refit the same four slots and 60 evaluations per slot. This is an additional research comparison, with a separate cost ledger.
2. Use the signed, measured difference at the observed extremum, the actual extremum, its timing and the whole-curve RMSE as before. Also display the opposite excursion, its time, maximum absolute error, first reversal and half recovery. These extra diagnostics do not change the first experiment's selection. Show margins under stricter hypothetical error thresholds without fitting again.
3. For the stricter refit, allow only model coefficients that have a path to the nominated output and **no path** to another measured output. Include algebraic definitions, initial conditions and delayed paths. Hold unsupported input coordinates fixed. Refuse a changed graph or any change to the other parameters. Recheck the original guards and exact equality of all other outputs on a fresh rollout. Keep the simplest qualifying exact candidate, then lower relative difference RMSE, then total loss. Otherwise report that no such correction was found.
4. Report the same whole-event scores for this policy. An absence of a comparable schedule precludes a transfer claim. Also run synthetic controls with a different input history and renamed, rescaled systems. Distinguish tests with supplied parents from public-task runs.

## Why the parameter restriction works

Let A(y) collect all parameters in the equation and initialization of y and its ancestors. Use the full declared graph, including expressions with zero fitted gains. For y other than the target, the subgraph of all its ancestors is closed under right-hand-side evaluation and initialization. A perturbation supported outside A(y) therefore gives identical initial values and the same vector field on that subgraph for any fixed admissible external histories. With deterministic algebraic evaluation and uniqueness of the ODE solution on the common interval, y is unchanged. Induction through a fixed explicit integrator gives the corresponding discrete property. Roundoff is checked independently. This is a structural sufficiency result. Coupled systems may leave no private coefficients even when other parameter changes could preserve a finite set of observations.

A graph addition can sometimes preserve the same property. Compare every equation, initialization, parent set, operator and coefficient in the other outputs' ancestor subgraphs. Require those subgraphs to be identical and verify actual trajectories. The result says nothing about the true biological system or the accuracy of an unchanged prediction.
