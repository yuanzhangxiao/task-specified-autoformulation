# What the equations support

Open `REPORT.html` locally in a current browser. This bundle contains training evidence only. All plotted observations were available to the original fits. The reported NMSE is the stored training loss under the corresponding observation mask. A good curve does not identify a physical process.

## Which denominator?

* `archive` covers the nine original pools. Every admitted fitted vector is audited. Only the originally eligible slots compete. Some vectors share the same structure or starting point.
* `conditions` covers 136 development conditions of the same systems. These use a smaller, separate probe library. Conditions can share data and prompts. Do not add these results to the main counts.
* `linked` is the supplementary nine-pool diagnostic with a richer set of connections to measured variables. It never supplies candidates to the other two groups.

Use `pool` to identify a comparison, `pool, candidate` for a fitted vector, and `task` for a public text. `percent` and `stride` describe observation noise and cadence. Event and step indexes in the tables start at zero. The viewer shows the public trajectory names. Event plots use 16-bit relative display precision for each trace. Scores and tests use the original numbers.

## Reading the results

* `decisions.csv` records the primary prediction, the scientific endorsement when available, and the best conflict-free lead. `lead_grade` says whether it is provisional. Blank means absent. `lead_minus_forecast` is a counterfactual difference on comparable pools. A blank difference is never a zero.
* `selectors.csv` gives every version and both scopes. `previous` is the previous independent reading, `selection` the new reading and `both` a sensitivity analysis retaining both sets of tests. `declared` means the executable properties alone. `complete` withholds endorsement wherever any part of the reading was left unexpressed. Earlier and later readings can cover different meanings.
* `public_statements.csv` links each quoted public requirement to its formal claims, roles, channels and unimplemented parts. The public graph checks are additionally retained. The interpretations were supplied separately before grading.
* `candidates.csv` gives every admitted vector, slot eligibility, prior and revised grades, cost, scientific choices and training NMSE. `rate_test` is the first assessment before adding the algebraic observation adapter. `before_process_audit` also predates the stricter material-transfer test. `all_claims_supported` requires a complete reading. A candidate can have several conflicting or open tests.
* `evidence.csv` gives the reason for each finding and includes comparisons to the older whole-input test. The raw predicate is evaluated before applying the required or forbidden role. `consistent` supports the particular claim in this equation. `unresolved` blocks certification. `conflict` contradicts a binding claim. None identifies the true mechanism.
* `events.csv` gives absolute errors in sampled maximum excursion from the start, nearest peak time and fraction recovered. Relative errors divide by the observed excursion or duration. `within_*` indicates compatibility with the simultaneous measurement bounds. It does not impose a threshold on a fit. `event_summary.csv` summarizes the selected models per target.
* `responses.csv` joins the raw and matched-control responses. The `established` field gives observed direction when the return is resolved. Zero means ambiguous. `attributions.csv` shows the held-state comparisons on these steps. Within each candidate and actor the zero-based index follows the same step order as the response rows. A missing actor or failed sufficient test provides no positive certificate.
* `solver.csv` contains the separately defined numerical sensitivity cohort and the checks with two integration methods. This analysis does not change any registered verdict.
* `observable_candidates.csv` and `observable_steps.csv` concern the separate filter for provisional presentation. Condition-level outcomes appear in `decisions.csv`. For the follow-up, `prior` and `replacement` refer to the original lead under the new reading and the lead after filtering. A missing replacement has no score. Informative step counts are separate from attribution. The original forecasts and endorsements are unchanged.
* `public_api.csv` checks decisions made using only the public inputs and fitted equations against the assessment using earlier receipts. `controls.csv` distinguishes the initial attempt on the first controls from the later tests. `calibration.csv` gives a separate controlled measurement simulation. These comparisons are development checks, not scientific ground truth.
* `summary.json` includes counts, calibration and source digests. `SHA256SUMS` covers the exported review files. Verify it after extraction with `shasum -a 256 -c SHA256SUMS`.
