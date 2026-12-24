# Does an expected difference survive plausible refits?

Exploratory analysis, 24 December 2026. A reversal in the training-only
sensitivity check motivates this comparison. Record the rule before
inspecting completed response content or using validation outcomes.
Retain the original primary decisions and scores.

For each training event window and statistic, form the range of predicted
levels in each family's sampled neighborhood. Use the points retained by
the preceding [sensitivity check](PHASE_C_LATENT_PREDICTIONS_SENSITIVITY.md).
The signed difference lies between the first minimum minus the second
maximum and the first maximum minus the second minimum. Normalize by the
training scale. Use a common numerical guard for that pair of neighborhoods,
the same rule as in the main experiment applied to the largest measured
grid change in each neighborhood.

Score a design by the distance of this interval from zero, setting it
to zero if it falls within the guard. Choose the largest positive score.
Abstain when none exists. This maximizes a worst-case signed separation
over the finite grid for one measurement. It does not guarantee that either
hypothesis is true, that the sign holds everywhere between grid points or
that the same direction transfers to a new schedule. Make these choices
for the whole menu and for each set of Qwen designs that survived both
of the primary direction checks. Compare them with their original rules
on the same outcomes. Skip any ostensibly distinguishing comparison
of equivalent coordinates.

Use a second, stricter audit to ask if two parameterizations of *different*
hypotheses could pass a common training threshold. For this question use
the smallest observed NMSE anywhere in the two sampled neighborhoods and
apply the same band to it. Report when this leaves only one family.
This audit cannot select a measurement. No validation score enters either
the neighborhoods or the choice.
