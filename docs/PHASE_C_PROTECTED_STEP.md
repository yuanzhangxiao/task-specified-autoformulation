# Retain a successful fraction of an attempted revision

Follow-up to [peak envelopes](PHASE_C_PEAK_ENVELOPE.md). The fitting
records show a particularly useful failure. A trial improved every block
but introduced a small extra peak. The check rejected the whole step. This
observation comes from fitting, before comparing the new omitted-event
scores. Fix the following policy for all eligible graphs.

* Keep the original result when the full step passes. If neither of the
  two endpoints passed for an arm, use the last endpoint with a direction
  and the original coefficients. Do not change topology, parameter bounds,
  targets, or checks.
* Simulate the fractions 1/2, 1/4, ... down to 1/256 until every continuous
  and discrete check passes. Then test four successive midpoints between
  the passing value and the next larger rejected value. Always record which
  actual simulations passed. The acceptable region need not be connected.
* Among passing tested fractions minimize the largest relative change over
  the original loss blocks, then NMSE. If no fraction qualifies return the
  original model. Charge every verification. Apply this to all three
  objectives and retain the peak objective as the primary comparison.
* Compare against the original compact candidate and the decisions made with
  the two full steps. Preserve the original experiments and the same held
  complement. The comparison is exploratory, using only development data.

With strict slack on discrete checks and a direction of strict descent on
every smooth loss, continuity implies some small enough positive step passes
in exact arithmetic. The trial direction may span several optimization
steps, and a detector threshold can have zero slack. No finite sequence is
guaranteed to find such a step or to improve an omitted trajectory.


## Development results

Use the decision records from the previous experiment as the source.

```bash
.venv/bin/python -m scripts.protected_step --root "$STEP_ROOT" \
    --source "$PEAK_ROOT" --workers 2 "$PUBLIC"/*/
```

On each variant the named and anonymized tasks gave the same numerical
results. Each row covers all 16 omitted public training trajectories. The
last two columns count correct insulin peak number and timing on the 11
meal schedules. All methods below passed 11/11 glucose checks.

| Compact graph or objective | Original NMSE | Perturbed NMSE | Original peaks | Perturbed peaks |
|---|---:|---:|---:|---:|
| No revision | 0.005755 | 0.009917 | 10 | 8 |
| Levels, with backtracking | 0.005611 | 0.009906 | 10 | 9 |
| Levels and paired differences, with backtracking | 0.005158 | 0.009906 | 10 | 9 |
| All blocks, full steps only | 0.005284 | 0.009816 | 10 | 7 |
| All blocks, with backtracking | 0.005073 | 0.009707 | 10 | 8 |

These are development ablations. The discrete protections apply to fitting
events only. The extra shape objective trades one correct omitted insulin
curve for a lower average loss on the perturbed task compared with using
levels alone. The independent integration discrepancy across all decisions
was below 0.0000062 fitting standard deviations.

On all 16 fitting events in the original task the largest acceptable
objective improvement among the tested fractions used just 46/4096 of
the proposed coefficient change. A shallow secondary hump on another event
was very near the prominence cutoff. This motivates a separate comparison
of already fitted graphs using a continuous measure of peak disagreement.
