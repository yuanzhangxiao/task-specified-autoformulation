# Feature refitting handoff for Astra

The numerical component is ready for integration. No prior solver, detector, study, prompt or dataset changed.

```python
from scripts.orion_feature_fit import solve

receipt = solve(
    study.rows, study.team.law.targets, transform,
    focus=group["focus"], references=[incumbent["review"]["report"]],
    limit=36,
)
```

The callback and displacement coordinates match `orion_aligned_response`. Each focus entry names a missed `shapes.trace` test by integer row, integer output and key. Supply the full incumbent report with its shape and paired response records. Every callback counts, including the origin and failed evaluations. Charge any engine derivative replays separately. Up to three nonzero, distinct, actually evaluated displacements are returned in `checkpoints`. Keep the original externally.

## Fitting and interpretation

- Average within each nominated event and output, then across these cells. Add an NMSE term weighted to contribute 2% of the initial feature loss when the initial NMSE exceeds the numerical floor.
- For timing, fit the two shoulder differences and a height margin against the strongest rival. For height use the measured time or the active simulated extreme as appropriate. For swings use either the measured indices or the simulated turns. If the simulator has no pair, guide it using both measured swings and three sets of shoulder and competitor differences.
- Constrain post-start cell losses using the aligned solver's remaining headroom, including worst-event ties per output. Also use the tighter of 8% local growth plus roundoff and the inherited cap. Bound mean deterioration on the fitting grid by the smaller of 0.5% and 0.0001 plus 1e-10. Protect matched signs, adequate responses, rare amplitudes and previously accurate levels. Recheck actual shape successes, recurrent misses, retained reversals and nonlinear constraints on every proposed checkpoint, including contractions.
- Rank complete nominated cells first, then individual hits, local objective and NMSE. The discrete detector alone counts hits. `diagnostics.scores` follows checkpoint order. `complete_cells` counts cells where all supplied tests now pass. `unresolved` can include partial successes. Even `fit_grid_adequate` requires independent admission on both grids, including prior commitments, domains, stability and structural support. A failed local search cannot establish that a graph is inadequate.

## Ranking integration check

The synthetic test `test_predicted_trough_moves_while_observed_interval_passes` isolates a potential blind spot upstream. The simulated curve on the measured swing interval is exact. The trough one sample later gives depth 2.6 for a measured depth of 1. A ranking score built only from the measured interval has zero focal residual. For an existing simulated pair, consider ranking an own-depth miss using its simulated indices against the measured depth. Similarly, an extreme error compares the simulated extremum with the measured extremum, which can occur at a different time. The refit already makes these distinctions. The ranker and final decision stay with Astra.

## Verification

All 16 new synthetic tests and 94 related tests passed. In the synthetic coupled ODE smoke test a zero-initialized input gain reached 0.99999997 in five callbacks. Both replay grids confirmed all shape tests and no losses of previous protections. This checks integration only. No benchmark study, validation or test data were accessed. Ruff passed for the two new files and outside `analysis/claude`. Repository-wide Ruff still reports 37 unrelated findings there. Astra owns the full suite and push after integration.
