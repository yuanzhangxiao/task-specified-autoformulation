# One final pass for recurring discrepancies

22 December 2026. This deployment rehearsal follows the all-training
[comparison plan](PHASE_C_FEATURE_REVISION_PLAN.md) and the
[additional stopping study](PHASE_C_FEATURE_STOPPING.md). We chose this
candidate after inspecting the all-training results, before scoring schedules
omitted from construction. This is a development decision. It does not
authorize opening the official validation or test splits.

## Candidate

Run the connected constructor, preserving its forecast, commitments and
specification assessment. The additional pass takes the following steps.

1. Group missed complete features by output and kind, including polarity.
   Skip this pass if none recur in at least two events, or if the equation
   cannot be differentiated by this adapter. The earlier response pass
   can still address a unique intervention.
2. Process all recurring groups using the same local sensitivity calculation
   and numerical protections as the comparison. Try coefficient-only fits
   first. Admit a refit only if it repairs a complete feature in its nominated
   group. A partial improvement alone earns no credit.
3. If no refit qualifies, try at most one ranked nonlinear term and one
   admissible direct or delayed input connection per group. Each fit
   starts from the same incumbent. No two edits are combined.
4. In either set of fits rank the admitted checkpoints by more complete
   repairs in the nominated group, more total complete repairs, fewer new
   states, dependencies, terms and operators, then smaller NMSE and stable
   index. Require that a winning structural edit also improve mean event
   NMSE on both numerical grids after removing whichever one event helps it
   most. The coefficients are held fixed for this calculation. Otherwise
   keep the incumbent. Stop after the first decision, including a rejection.
5. Independently recheck the winner with the original order of comparisons.
   Export one model per task and replay all training schedules after unpacking.
   No alternative policy, held-out target value, case name or domain-specific
   threshold enters this decision.

For \(d\) outputs, group count \(g\le 7d\) since each output can have an
endpoint, two times, two levels and two reversal types. This costs at most
\(3g\) extra optimizations with at most 36 solver evaluations each, and
at most three audited checkpoints per optimization. Ranking, audit and
export are additional costs. A selected equation adds at most one term,
one state and two constants. Existing total limits remain in effect.
This is a budget guarantee. It gives no global optimization guarantee.

## Invariance check

The matched study exposed last-bit variation in the constrained solver
when the order of otherwise identical response comparisons changed.
Use numerical event positions, output position and starting index to
order the comparisons during the new pass. Re-evaluate admission with
the unchanged original reports. Repeat the calculation with renamed roles
after compilation and compare the actual fits, choice, costs and forecasts.
This probes the final decision only. Reading an independently rewritten
prompt is a different experiment.

The diagnostic removal and warm restart studies are separate controls.
No search can infer biological meaning or identify a unique mechanism
just from improving these data.
