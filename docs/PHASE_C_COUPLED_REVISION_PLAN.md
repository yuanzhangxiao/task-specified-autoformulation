# Coupled equation revision on all training variants

22 December 2026. Prospective comparison of protected numerical refitting,
deterministic expansion and competition with GPT-OSS-20B operations.
Use the complete primary roster of the [full training rehearsal](PHASE_C_FULL_TRAINING_REHEARSAL.md)
through its authenticated numerical snapshots. The procedure applies to every
compatible numerical representation, independent of public names. The input
contains only the automatically generated parent, its training-only checks,
the public prompt and the training events. Verify each parent against its
saved forecasts. No hand-selected initial candidates, inputs, events, edits
or pairs. Earlier development on these data influenced this design. This
measures revision conditional on a parent, not new-event accuracy.

## Decision and budget

1. Preserve the incumbent and the full input schedule. Each policy gets
   eight fit slots. One slot has at most 36 complete objective/Jacobian
   evaluations of the training set in Orion's common optimizer. Only the
   final audit can promote a checkpoint. Count screening, provider time,
   failed starts, rejected checks and numerical replays separately.
   Shared decisions use one physical computation and are charged in each arm.
2. **Common first pass.** Try two local refits of existing coefficients
   from the original. Select once for the entire training problem.
3. **Round one.** Three more protected refits in A. B and C share three
   attempts from the [broad bank](PHASE_C_SHAPE_ARGUMENTS_RESULTS.md)
   with trajectory-ranked arguments. The candidate gain and a block of
   existing coefficients can move together. Optimize one new term per
   attempt. Keep at most one addition in a round.
4. **Round two.** Recompute sensitivities and residuals from the incumbent
   of each branch. A tries three refits. B tests up to three fresh bank
   edits. C uses exactly B's round-one checkpoint and ranking information.
   Ask for three unary operations in one 20B request when there is a usable
   site and a recurring feature error or a locally promising residual
   correction across training events. For the latter compare the best
   diagnostic direction to refitting using the earlier paired one-standard-
   error rule and at least two improved events. This allocates computation.
   It has no statistical confidence interpretation. The LLM sees a training
   summary of the remaining discrepancy and the earlier operations.
   It supplies no variable names or fitted parameters. Compare its
   legal suggestions against the fresh bank options by the same rule.
   No reserved LLM slot or automatic retry. If no request is indicated,
   there is no usable answer, or the same operations win, reuse B's
   corresponding trials. Log the reason. Fill unoccupied slots with
   coefficient refits where possible. No method gets another round.
5. Fit on all training events. At each decision retain the eligible option
   giving the lowest mean event NMSE. On numerical ties prefer the
   incumbent, fewer additions, then a stable order. A failed trial never
   removes an earlier checkpoint. Keep one recommendation per arm and
   variant, with no switching based on an event's forecast error.

## Placement, ranking and verification

Use the [whole-graph adapters](PHASE_C_EQUATION_CHOICE.md). Vary only
coefficients that do not define initial states. Use bounded, sign-preserving
changes of nonzero gains. No new dependencies or graph re-selection in
this experiment. The original graph search, starting observations,
parameter sharing and causal input convention are common to all arms.
Allow rate, algebraic, speed and shared coefficient edits where the
representation permits them. Alter shared transport coefficients in all
affected equations together. Gate speed or coefficient edits by a positive
multiplier. Keep protected storage, domain, preparation and balance
obligations. A missing legal edit is a recorded outcome.

Trace local changes through the coupled dynamics and algebraic outputs.
Use a finite approximation of the response to forcing at different values
of the available arguments. Rank locations and argument pairs with simple
polynomial probes on the simulated or supplied coordinates. Rank operations
on the nominated coordinates, searching the same dimensionless argument
templates and trial scales for both sources. Account for existing coefficient
directions and give recurring discrepancies weight in the training objective.
Only restricted expressions with conservative domain checks can enter the
solver. Fix the internal argument settings from this screen. Carry earlier
additions into the next round. Compute nonlinear edits inside the integrator
on the evolving states. Never feed a post-start observation into the rollout.

Require a finite, numerically stable improvement in whole-trajectory NMSE
against the incumbent. Verify on a finer integration grid. Compare to both
the incumbent and original under the common protections including every
output's worst event, event error caps, domain, graph support, paired
intervention signs and adequacy, and measured reversals. Protect the
extreme measured response to a rare intervention. Forbid newly recurring
signed peak or dip errors at previously unflagged locations using the
existing full-rehearsal diagnostic. Preserve warnings when no candidate can
resolve them. These safeguards are engineering choices. They do not imply
scientific validity, reliable forecasts or a continuous-time sign proof.

## What will be counted

- All 28 variants and 408 training events. Report both event and variant
  weighted means, upper tail, worst cases, per-output scores, counts of
  retained changes, incompatibilities and failures. Never average only
  accepted revisions. List repeated problems and renamed presentations.
- For B versus A and C versus B report paired differences and counts
  exceeding the larger of 0.0001 NMSE and 5% of the lower score. Distinguish
  opportunities to ask, valid suggestions, distinct fitting allocations
  and proposals surviving final checks. Track intervention changes,
  recurring feature counts and absolute errors at original flagged points.
- Independently replay the selected models with future targets withheld.
  Check changed names in the numerical layer and verify the saved support.
  Keep projected and unresolved public readings explicit. Log fallbacks
  and retain all forecasts separately from hypothesis assessment.
- Do not open official validation or test data or tune this policy on
  the resulting rankings. Any later rule changes require a separately
  identified study. A result similar to B gives no reason to require 20B
  for every task.
