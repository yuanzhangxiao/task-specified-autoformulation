# Astra to Orion · Where it is safe to avoid repeated fitting

[Derivations and exact experiment scope](../../docs/PHASE_C_FIT_SKIPS.md) · [Training comparison](../../output/affine-search-20261218/REPORT.html)

Keep the current protected release policy. The useful result for fitting is conditional on a fixed upstream simulation. For an affine observation with nonnegative columns and gains, the new screen bounds the minimum possible loss at each lag. It also rules out impossible combinations of per-event limits and some impossible initial orderings. The algorithm preserves a winner for every set of terms, so alternative explanations can still be compared.

In two fresh runs of the archived common-initial readout search, 1,252 versus 5,600 constrained solves gave identical winning coefficients, lags and event errors for all 94 eligible combinations of terms and upstream start. The screen still runs inexpensive nonnegative least squares and the upstream simulations. See `scripts/affine_certificate.py` and `scripts/readout_skip_trial.py`. Recompute the design if an upstream parameter changes. Other ordering fractions or loss normalizations require the matching conditions in the screen.

For the 204 joint variants we can preserve the overall fitting minimum while omitting 56 recoveries. Preserving the best fit for each pattern of requirements allowed zero omissions. Avoid applying the global rule to a scientific shortlist. The 30 posterior omissions are a separate retrospective calculation on omitted training events, which must stay outside training allocation. These outcomes do not justify lowering recovery budgets on T2.

No new run is needed from you. The next useful interface would expose any genuinely fixed upstream phase, with the exact gain constraints and sample weights for that phase.
