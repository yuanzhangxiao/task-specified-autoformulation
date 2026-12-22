# Response fitting handoff

**Ready to pin before panel use.** SHA-256 of `scripts/orion_response_fit.py`
is `d2f0d2e7e4645fc911682214946f9328a73a994b5aef6782d2481b15a6bd6b9a`.
Bind the prior coupled fitter, shared research code, NumPy and SciPy too.

```python
from scripts.orion_response_fit import solve

result = solve(rows, targets, evaluate, focus=pair, limit=36)
```

Supply one informative training contrast from `Study.report`. Same
engine, displacement box, `calls`, `checkpoints` and `diagnostics` as the
coupled solver. No slot parameter. Pass full public rows including schedules
and `train_` IDs for `schedule_pairs` to check all pairs. With minimal
time/target rows only the supplied event pair and its companion targets are
checked. Keep the caller's immutable incumbent,
final admission, refined replay, source binding and resume outside the solver.

## Fixed rule

Difference the two trajectories and both Jacobians on the inclusive suffix
beginning at `start`. Verify the first absolute observed extremum, time and
observed RMS against the training rows. Recompute predictions at the origin.
Let R be contrast RMSE divided by observed contrast RMS and E the absolute
error at that extremum divided by its absolute observed size. Minimize
`L = (R/0.5)² + (E/0.2)²` plus mean training NMSE weighted by
`0.02 L₀ / max(1e-12, NMSE₀)`. No changes to the equations are made here.

- The local constrained least-squares step uses the same normalized box for
  all coefficients, including a new gain starting at zero. Backtrack on
  actual callback predictions. Charge all attempts including the origin
  and numerical failures. Keep at most three nonzero measured alternatives
  ordered by L. Smaller verified displacements provide conservative options.
- Require improvement in L and the combined objective. A cell may increase by
  up to 8% plus 1e-8, and mean NMSE by 0.5% plus 1e-10, relative to the origin.
  The cell limits also bound each target's worst event. Retain previously
  successful extremum levels and reversals, with no new repeated signed misses
  under the local coupled detector.
- Preserve previously correct signs at observed extremes. For each adequate
  response retain both thresholds and limit increases in R and E to 0.025
  and 0.009 respectively. For the focus, protect each passing component
  separately and require each failing component to stay level or improve.

These are proposal guards on the fit grid. Recheck at higher resolution,
including domain, starts, support, peak timing and shape, against both the
original and incumbent. A good observed difference can include changed
auxiliaries. The result cannot establish causality, global convergence or
the need for a new equation.

## Verification

31 synthetic tests plus 95 related tests passed. A separate smoke check on
the synthetic cascade in `tests.test_coupled_revision_rank.training` used
`numeric.Engine` with four RK4 substeps and independent eight-substep replay.
On the largest initial R, refitting reduced R from 0.3293 to 0.0955 in four
calls. Supplying the planted saturating term with zero gain recovered 0.4000
in seven calls with R below 1e-6. All proposed checkpoints retained the
previously adequate contrasts. These are synthetic checks of the numerical
interface. No rehearsal results entered this design.
