# Do the provisional gains survive the next decision?

This secondary training comparison follows the [cost analysis](PHASE_C_SIMPLIFICATION_AUDIT.md)
on 22 December 2026. Preserving every captured feature of the lowest-error
admissible expansion costs 19 terms across the suite, against 13 for the
simplest option and 48 for the lowest-error expansion. Five equation choices
changed. Those numbers come before the final response step.

## Fixed test

1. Apply the third rule of that analysis to every available equation pool.
   Require the original admission, the common NMSE band, and all successes
   specified by the rule. Carry forward the other cases. Count all public
   presentations. Change neither the original choices nor the observations.
2. On a changed equation, replace only the simplification decision after
   the last committed coefficient refit. Use the original response optimizer,
   two refit attempts at most and four possible graph fits. Compute the
   missing response and route ranking anew. Apply the same checks and the
   original early stopping. No import of the alternative solver's success.
   Where the starting point is identical, reuse its complete primary
   outcome. No additional candidates can enter either search.
3. Independently re-evaluate the changed equations and chosen continuations
   from permitted schedules. Report actual counts, training errors, gained
   and foregone measurements and any lost repairs. Count the original
   fitting effort for shared decisions. Compare the two complete policies
   without selecting between them on individual tasks.

This is a sensitivity analysis prompted by training results. Its measurements
do not establish a new official recommendation or guarantee behavior on
unseen examples.
