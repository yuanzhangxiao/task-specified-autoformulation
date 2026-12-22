# When should the fitter try to recover a missed feature?

22 December 2026. Prospective diagnostic, after seeing the feature counts and
examples from the [combined procedure](PHASE_C_PROTECTED_REHEARSAL_RESULTS.md).
Use the same rule on every compiled model. All data in this investigation
are public training events. Keep the original recommendations sealed.

## Question and unit of credit

Take the final combined model, including any earlier intervention repair.
Freeze the existing feature detector, timing and magnitude tolerances,
response checks and training scales. A feature is one of the following on
one output of one event.

- The endpoint.
- The height of a maximum or depth of a minimum. Require both the prediction
  at the observed time and the predicted extreme to pass.
- The time of the maximum or minimum.
- A high–low–high or low–high–low pattern. Require all three times and both
  swings on both clocks. A missing turn can fail several checks but earns
  at most one complete pattern.

Also report the individual tests and the earlier, weaker reversal criterion.
Events without an applicable test contribute no opportunity for that feature.
A repeated miss means the same output, feature and polarity fail in at least
two training events. These are repeated observations, with no claim of
statistical independence. Rank by the number of missed events, then the
fraction missed, then output position and a fixed feature order. Supply only
the failing tests of that group to the numerical objective. A variant label,
event name, domain-specific time or physical threshold cannot select an edit.

## Decisions and cost

Compare retaining the parent, optimizing its coefficients again and allowing
one small equation change. Each proposed change begins at the same parent.
Rank adjustable coefficients and additions by the first variation of the
coupled trajectory on the missed feature and the remaining trajectory.
Project out local coefficient changes when screening additions. This is
a ranking heuristic. The nonlinear replay determines success.

For each group allow at most three fits of 36 evaluations each, with at
most three audited checkpoints per fit.

1. Refit existing coefficients without changing the graph.
2. Try one bounded dependence on an already declared argument, its square
   or the product of two such arguments. The original argument scaling and
   signed rate or positive multiplier conventions apply.
3. Try one admissible direct input or first-order input filter. Require a
   path to the nominated output and repeat the graph and support checks.

Each edit can add at most one term and one state. Preserve the original
two nonlinear correction and one input-route limits. No special functions,
extra empirical time series, event-specific coefficients or extra latent
banks may be added. A mathematically simple term still needs scientific
interpretation. Count states, terms and fitted constants explicitly.

The proposed economical rule tries coefficient fits for up to three
repeated groups. Only if none qualify does it try the available structural
edits for these groups. Require at least one completely repaired focal event
for a refit and at least two for an added term. Prefer unchanged structure,
then more complete focal repairs, more complete features overall, smaller
structural cost, smaller training NMSE and deterministic order. Keep one
candidate, never the sum of independent repairs. Stop here.

Use the same pool to measure the effect of stopping after the first group,
examining all repeated groups, including single-event discrepancies,
requiring only one repaired event for a structural change, or admitting
partial gains. A paired ordinary trajectory-loss fit uses the same starts,
coordinates, structures and caps. Report actual work separately from the
maximum budget and charge every eligible attempt to the policies using it.
Do not choose different policies for individual tasks based on scores.

## Admission and verification

Require a common new success on two replay grids. Keep every existing passed
test, measured reversal, adequate intervention and protected sign. Preserve
the existing caps on worst event, target and event error, and require stable
domain, initial-value, stability and pathway checks. Allow at most the prior
intervention allowance in aggregate loss, the smaller of 0.0001 and 5% plus
roundoff. Report score changes, including degradations. Preserve previous
commitments and always retain the incumbent on failed or unresolved attempts.
Verify selected models independently and repeat with names blinded after
compilation. Nothing in this step changes the specification judgment.

## Evidence beyond fitting

The main result uses all training data. Separately use the four existing
identifier-only partitions in `orion_complements`. Physically remove each
fold's events before constructing the parents. Use each fitting complement
for the complete connected search, feature detection, scaling, ranking and
selection. Seal decisions before scoring the omitted schedules. Use only
permitted forecast inputs at prediction time. Report paired gains and
losses in complete features and NMSE, failures, coverage and stability by
numerical dataset. These are internal robustness checks. They cannot rule
out development bias or identify an unobserved intervention. The official
validation and test splits stay closed.
