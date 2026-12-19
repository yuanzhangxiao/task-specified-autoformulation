# Simultaneous response repair on fitted graphs

19 December 2026 · Development plan following [research freeze 3](PHASE_C_GRAPH_RELEASE.md). Keep the frozen engine, challenge decisions, public prompts and splits unchanged. None of the official validation or test events can be read. The T2-hard sign reversal and the already reported omission scores motivated this experiment. This is a development comparison, with no claim of prospective confirmation on those events.

## Questions

1. Can the same equation structure and new shared parameters correct a reversed response while preserving successful responses to the same intervention?
2. Under a matched extra fitting allowance, do graph changes help? Compare broad nomination based on absolute level errors with nomination based on the unexplained difference between matched training events.
3. What changes when applying the same policy independently to each training complement? Count withheld forecasts, including complements that lose the only informative schedule. A single observed intervention cannot establish the response on a new schedule.

## Inputs and diagnostic

Read a public prompt, training events and the corresponding verified research freeze 3 decision. The frozen entry point can regenerate the parent. Verify the parent, observations, graph, initialization, coefficients, scales and fitted sources before editing. Preserve the parent when it abstains or no qualified improvement is found. This first intervention solver targets the integrated equation interface. Other engines can be audited but should retain their decisions if no compatible editor exists.

Use the existing training schedule pairing rule. Align time, measured initial values, input and auxiliary starts, static settings and all but one external history. Keep both zero versus active and active versus active changes. Compute post-change differences between two whole rollouts for **every** observed output. Orient comparisons by maximum input excursion then event identifier. Reversing the orientation changes both signs. Auxiliary changes are reported, since these pairs alone do not identify which signal caused the difference. A clean pair has no changing auxiliary. All qualitative statements are about the fitted model and the observed experiments.

Select a repair witness from informative, clean contrasts whose fitted value has the opposite sign or is zero at the observed maximum absolute difference. Ignore changes indistinguishable from local roughness or roundoff for nomination. Prioritize failures of the response to an input with a successful output, then relative discrepancy and observed signal. Use the same ranking for every channel. No benchmark name, prescribed intervention, event identifier, domain label, desired sign or particular time may determine the edit. Use a single round and disclose remaining conflicts.

## Prespecified protections

* Use the existing active interval, signal floor and contrast criteria. The difference-curve RMSE must be at most half the observed difference RMS, and the absolute error at the largest observed change must be at most 20% of its magnitude. Both conditions already apply to the strongest required single-event response. Extend them to the failed secondary output. These tolerances guide development. They carry no statistical confidence claim.
* In addition require the fitted largest absolute change to have the right sign, its magnitude within 20%, and its time in the connected neighborhood of the observed extremum where the signed signal still reaches 80% of its observed peak. This scale-free timing rule avoids a fixed time unit. Report the actual extremum time, time of half recovery, first reversal and errors over the entire curve. Keep timing, late recovery and peak height separate.
* On an already adequate output of the **same pair**, preserve its successful sign, peak-time accuracy, peak error and full difference RMSE up to numerical roundoff. Retain the existing sign and adequacy of every other informative contrast and the original landmark protections. Keep limits on all absolute trajectory losses from the common protected fitter. Allow 5% increase in pooled NMSE, 10% on targets and events and no increase on the previously worst event per target, subject to the existing numerical tolerance. Record any failed conditions, even for a numerically attractive candidate.
* Recheck the effective public graph, contracts, numerical input responses, initial values, measured domains, finer integration grid, interval guards where used and actual forecast from initial observations only. Original warnings remain visible. Never authorize a forecast after an earlier abstention. Keep revised models as experimental challengers separate from the registered forecast. No scientific claim is inferred from an optimizer termination.

## Work and selection

For one witness compare keeping the parent, changing its coefficients, admitting a broader graph and editing its graph for the response. Keep at most four fitted proposals per active arm, with the same per-proposal local fitting and optional continuation limits. Share a deterministic finite menu of sensitivities and a fixed-rate conditional projection when possible. The wider and targeted arms use the same primitive operations. The difference is how proposals are prioritized. Count screening, projection, optimization, replay and failed attempts separately. Equal fitting allowances do not imply equal CPU time. A failed narrow proposal is evidence to widen the adjustable block if its immutable predictions rule out a repair.

Use the least additional graph complexity among qualifying repairs, then prefer the smaller response error, then smaller training loss, then deterministic order. Report the best qualified result per arm as well as the final choice. Recheck the numerical result independently. A candidate that fixes only the sign is diagnostic. If no proposal qualifies, retain the incumbent with the deficit explicitly reported. A failed search does not refute the mechanism.

## Evaluation

Use all 28 existing development variants. Regenerate or use the exact matching launch receipts for the full set and four disjoint whole-event omissions per variant. Each fit sees only its own complement, and no parameters, model choice or selected pair pass from full to fold. Seal all choices before computing new omission scores. Retain the original scoring convention of post-initial event errors normalized by training variance, then equal target and event weighting. Preserve the complete-coverage criterion with mean NMSE at most 0.10. Report matched changes and warnings separately. Score paired differences among omitted events only when both predictions were made by the same fitted model. Report when no such pair exists.

Use renamed systems, changed units and synthetic positive and negative controls, including a new schedule, to check transfer. Repeated versions of the same scientific problem provide no independent replication. Keep optional improvements after first results distinct. Any control selected using prior scores is exploratory.
