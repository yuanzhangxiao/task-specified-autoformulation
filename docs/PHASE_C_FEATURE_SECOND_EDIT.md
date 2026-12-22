# Is a further equation change justified after a successful repair?

22 December 2026. Exploratory depth check after seeing the full-training
[one-pass results](PHASE_C_FEATURE_LAST_PASS.md). The comparison of a
second refit with stopping found no further gains there. We had not yet
scored any omitted schedules. Keep those first decisions, their numerical
checks, the separate deployment candidate and the official data split
unchanged. This experiment asks about search depth within the original
interpretability limits.

Only continue from a supported first repair. Reuse the
[second coefficient pass](PHASE_C_FEATURE_STOPPING.md) on the top three
remaining recurring groups. If it returns an admissible proposal, keep its
decision. If it nominates nothing, allow the same ranked term and input
route per group as in the first pass. This costs at most six more fits of
36 requests each per eligible model. An unsupported or rejected winner
ends the search. Never substitute another choice after seeing any evaluation
outcome.

Use the same ranking and complete-repair requirement. Check every previous
commitment against both the intermediate and original fits. For another
equation change require a positive mean NMSE improvement even after
removing the event that helped most, on each grid and relative to both
previous fits. The original limits of two extra nonlinear terms and one
input route across the whole pipeline still hold. There is no third pass.

Run on the full training set and on each of the four physically separated
training subsets, with no access to omitted responses during construction.
Report work, new changes and additional complete gains and losses relative
to stopping after the second coefficient pass. When no choice changes, the
same predictions and scores apply. Any changed model requires an independent
schedule-only forecast and paired reassessment. Include all original
variants and do not choose a winner separately for each benchmark using
the omitted-event evaluation.
