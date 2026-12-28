# When should a scientific repair receive additional fitting starts?

28 December 2026 · Supplement to the [original plan](PHASE_C_VERIFICATION_FEEDBACK_PLAN.md)

## What motivated this additional check

I reviewed the operational training forecasts before the auxiliary fits and validation comparison finished. In the primary replay, fixed edits produced nine selected passes of the executable checks. Adaptive feedback produced eight. In the one differing system, the first five edits had one family with several scientific passes, all outside the parent's accuracy tolerance. Prioritizing another member of that family displaced an untried kind of local repair that worked in the fixed arm.

This is a follow-up informed by a known failure. It is exploratory, including on the same development validation schedules. Keep the three registered fitting policies unchanged. Do not use any new validation outcome to motivate, rank or modify this control.

## One additional policy

* Use exactly the enrolled interventions, parent diagnoses, training observations, menu, screening, evidence-based first five nominations, optimizer and settings of the feedback policy.
* Compute the same progress scores on the first five pairs. Only adapt the remaining five if some protected progress is also competitive with the starting parent. Use the registered tolerance, the larger of 0.0001 NMSE and 5 percent of that parent's loss, throughout. Progress can be a newly satisfied property, a conflict becoming unresolved, or lower loss. Name these separately.
* If the condition holds, follow the same second wave as in the original feedback arm. Otherwise take the next five entries of the parent's initial evidence-ranked list of ten. Preserve the ranking across the wave boundary. Use the usual same-equation substitutions if the menu is exhausted. The new arm never sees the fixed list's ranking, fits or outcomes.
* Charge all 20 starts per intervention even when the immutable numerical cache supplies identical results. Count distinct numerical work separately. Report exact overlap in the two waves. Admission, scientific protection, forecast selection, alternative hypotheses and scoring stay unchanged. Never pool these starts with another policy's to choose the best forecast.
* Report changes to each affected intervention and separate the motivating example from other outcomes. If this merely recovers the fixed policy's decision, say so. The same frozen training boundary and full nine-system validation roster apply. Do not claim superiority without independent evidence.
