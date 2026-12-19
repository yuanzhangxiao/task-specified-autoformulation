# Prefix-only fits with the intervention response assessed later

19 December 2026 · Additional development sensitivity for the user’s canonical T2-hard example.

This check was planned after seeing the full training response. It asks how the same pipeline extrapolates later observations of the same intervention. The example, time fractions and scoring question were chosen during development. No independent test performance is implied.

1. For each public training event cut every sampled array at one quarter or one half of its duration, inclusive. Keep the original public prose and covariates. Make disjoint output folders containing just the prose and the truncated training records. Bind the exact contents before searching. Missing future target values cannot affect construction, initial values, scaling or selection.
2. Run the entire exact-preservation procedure independently in each folder with no supplied models. The algorithm can abstain, issue only its original model, or return an experimental correction. Do not require or supply a particular target, response, time or pairing. Seal the entire set of choices before computing any new scores.
3. Give each model only the initial observations and the authorized input and auxiliary histories through the original horizon. Never restart at the cut. Score only samples strictly after the cut. Report withheld or failed events, change in target error, and the measured and predicted differences for the originally studied pair at the full-response extremum, if withheld. Compute all target errors in absolute units. If the predicted series fails a rollout guard, do not score or silently switch models.
4. The full-run nominated pair may be identified only during readout. Check invariance of every other output on common successful predictions. Neither improve the search procedure nor choose a cutoff after viewing these new scores.

The original experiment and the paired full replay are separate. This check can reveal fragility when recovery data are absent. It does not simulate a new infusion or identify its causal mechanism.
