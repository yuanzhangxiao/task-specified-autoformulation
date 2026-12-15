# Can an age model explain both declines?

This development experiment follows the [full age comparison](INCIDENCE_ALL_AGES.md). The pooled European age profile has already been inspected. This study changes the explanatory objective and does not revise earlier forecast scores.

## Information and cost

One batch of 24 fresh independent GPT-OSS-20B proposals. Paired seeds 100–111 use the public description with and without the earlier biological cues. Both get the same 18 European age groups, a request to explain the observed declines and intervening rise, and the original ODE interface. No prior equations, coefficients, collaborators' documents, individual records or external rates go to the model. Retain malformed or failed calls as failures. The open group counts once. Average rates over 85–94 under uniform exposure and check 85–89 and 85–99 as sensitivities. All ages in the European table are development data.

Normalize only the prior unambiguous notation cases. Fit each accepted proposal using the previous eight-start grouped Poisson likelihood. Advance the lowest deviance parent per prompt arm. Separately test the earlier all-age leader as an existing-model control. It has a free background and a product with one squared factor. Keep those components and refit their coefficients. Compare the original collaborators' form only as a frozen reference.

## Revision

Apply the same procedure to every advanced parent. First try the identical structure with a fit that protects the curve across groups. If the parent fails to reproduce the shape or has a relative error above 10%, try a small library of output edits. Let R be its existing nonnegative contribution before scaling. Keep its differential equations and initial-value rules. For a parent with an explicit prior background B, retain that separate coefficient.

    I(t) = S R(t) exp(−k t^p) + B + A exp(−h t)

Time t is age in centuries. Compare no attenuation and powers 1, 2, 4 and 8. Cross these choices with no transient, a decaying contribution, and a decaying contribution plus a constant. Do not duplicate an existing constant. No age cut points, individual band adjustments or external coefficients. S is positive. New active gains and decay rates are positive. The extra terms describe shapes. Their biological meaning is open. The grammar, bounds and thresholds are human choices motivated by the pooled data. The runtime chooses the edits.

Compare a count fit to a fit with explicit error limits, adapting the idea of [Orion's protected refit](PHASE_C_PROTECTED_READOUT.md). Check the instantaneous rate and state signs on the grid and verify forecasts at higher resolution. Local numerical failure cannot prove impossibility.

* Each predicted adjacent difference must have the observed sign. For declines require at least half the observed gap. Use age groups in their original order.
* Cap the absolute percentage error of each group at the larger of 5% and 110% of its original error. The worst original group must not worsen. Cap aggregate deviance at 110% of the parent's and compare the mean percentage error at 25–84 against the larger of 2% and 110% of its original value.
* Prefer a successful same-equation repair if it already passes and has no group above 10% error. Otherwise rank admissible alternatives by Poisson deviance, preferring fewer added coefficients within 5% of the best. Report abstention and the closest misses if no repair passes. Treat 10% as a separate adequacy target across groups. A relative improvement need not be adequate.
* Report every parent, the unconstrained and guarded fits, and their status. The protection limits and adequacy target are exploratory, without clinical significance.

## Evaluation boundary

Freeze the European shortlist and unscaled predictions before comparing populations. The earlier Canadian subset and Israeli observations cover 55–69 only. Compare all six rates with no refitting. A secondary diagnostic scales on 55–59 then scores 60–69. Assess the full curve separately on the US SEER 2013–2017 incidence table where available. Integrate under one year and ages one through four separately for its different grouping. No scores from these populations may be used to select, edit or tune a model. Previously inspected populations are retrospective transfer checks. Age profiles mix birth cohorts, sexes and sites. Neither a good fit nor transfer proves the hypothesized mechanism.
