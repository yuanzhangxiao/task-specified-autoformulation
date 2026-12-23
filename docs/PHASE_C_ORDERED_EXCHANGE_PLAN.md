# Follow-up on correlated measurement errors

Registered 23 December 2026 after the [original assessment](PHASE_C_ORDERED_ASSESSMENT_PLAN.md)
and the first independent scores. The first study showed a failure when
using independent Gaussian errors on positively correlated time series.
This follow-up uses fresh data. It cannot change a previous answer.
[Settings](../configs/phase_c_ordered_exchange_v1.json)

## Primary question

Can the same A-fitted predictive models guide *two* scientific exclusions
when only whole-event exchangeability is justified? Continue to assess one
declared driver and target per system. No class posterior will be released
under this weaker observation assumption. No official splits or tuning.

## Rule to lock before outcomes

Use the previous broad A-only fit and the supplied nominal error scale for
ranking. The base working likelihood treats the measurement errors as iid.
Group events by the full other histories and identical preparation. Ignore
groups with identical query histories. Inside each group, take centered
differences at times when queried input prefixes differ. The history
comparison keeps only those times where **every** current queried input
in that group now agrees. Exchange the entire error vector within each
group. The same permutation acts at every retained time. If no group
supports a comparison, make no corresponding exclusion.

For each whole-event assignment compute the working Gaussian likelihood
ratios of C and H to N, integrated over the A-updated coefficients. Use
the A-updated class weights conditional on an effect, without the diffuse
reserve. First mark the best 2.5% of assignments by the H likelihood ratio
on the history comparison alone. For the overall comparison rank the
weighted sum of both full likelihood ratios, counting H twice on marked
assignments. Exclude N on the best 2.5%. Exclude C only if both tests pass.
Round down each capacity, withhold at boundary ties. Enumerate the group
through 4,096 assignments. Otherwise include the observed assignment and
399 independent uniformly sampled assignments with replacement. Randomness
depends on the design and a preregistered seed, never on outcomes. Control
one system's family of scientific decisions. The independent-error fit
guides ranking, it provides no observation-law guarantee.

Secondary comparisons on each packet use the same permutation scheme
without the history bonus, a rule that uses only the predicted means with
the history bonus, and the earlier Gaussian ordered rule with correlation
ignored (original 200 grid locally and 400 for external systems). The
Gaussian comparison is intentionally invalid where its assumptions fail.
No outcome-driven choice between methods.

## Two fresh evaluations

1. Use the earlier crossed input design and matched broad equations. For
   1,200 systems per class use the same underlying coefficients and normal
   innovations across four conditions. Independent normal errors, stationary
   Gaussian AR(1) errors with correlation 0.8, those same correlated errors
   scaled within each event by a common independent square root of
   `3/chi_square(5)`, and a deliberate violation adding `0.75 u` to the
   correlated measurement errors at current queried level u. This last
   case is a driver-dependent calibration bias, not evidence of an effect
   of the driver on the physical system. Use distinct streams from the
   earlier study.
2. Orion supplies newly generated anonymous controls with different equation
   forms and independently varied observation laws. Hold the truth and
   stratum key until the entire assignment file is locked. Record all
   comparator decisions at the same time. No change to the first challenge.

For every condition and method report false exclusions by true class,
ability to challenge an incorrect ban, ability to establish memory, any
correct exclusion plus an additional unit for correctly establishing
memory, and degree of abstention. Include matched differences in reward.
Treat stress controls violating exchangeability separately. No probabilities
of physical correctness can be inferred from a permutation rank.
