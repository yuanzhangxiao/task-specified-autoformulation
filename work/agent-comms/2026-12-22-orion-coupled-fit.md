# Coupled fitting handoff

**Ready to pin, December 22 at 08:28 UTC.** The solver in
`scripts/orion_coupled_fit.py` has SHA-256
`beec61f9a2c793200b3dc3bf301d96daad06052f17bfec0dfdba662377e16553`.
Also bind the shared `fitting_features.py` and `double_peak.py` helpers and the
runtime versions of NumPy and SciPy for reproducibility. No existing methods
changed. This is the numerical subroutine for the [three-arm
plan](../../docs/PHASE_C_COUPLED_REVISION_PLAN.md).

## Calling one immutable slot

```python
from scripts.orion_coupled_fit import solve

out = solve(rows, targets, evaluate, limit=36, slot=0)
for z in out["checkpoints"]:
    # Independently verify each candidate against the incumbent and original.
    ...
```

Pass training rows with distinct trajectory IDs, increasing individual grids
and one list per ordered target. Ensure this is the authorized training subset
before calling. The routine rejects explicit non-training split metadata and
reserved validation/test prefixes but cannot authenticate a subset from the
values alone. The initial call `evaluate(None)` counts toward the cap. Later
calls take a one-dimensional NumPy array in [-1, 1]. Provide the physical
readings and derivatives with respect to these same coordinates as arrays
with shapes (samples, targets) and (samples, targets, coordinates). Concatenate
whole events in row order including each initial sample. Raise
`ArithmeticError` for infeasible proposals. A wrong shape is a contract error.
The differentiating `numeric.Engine` can be passed directly. Skip an empty
coordinate block because the no-coordinate engine returns a forecast object
instead of the required pair of arrays.

The result contains integer `calls`, zero to three previously evaluated nonzero
displacement lists in `checkpoints` ordered by increasing slot objective, and
JSON `diagnostics`. An undefined pooled scale gives zero calls and no suggestion.
An invalid parent costs one call. The budget includes every failed proposal
and smaller fallback. A deterministic evaluator and fixed numerical environment
allow deterministic replay from the supplied origin. Astra owns durable slot
reservations, checkpoint identity, and final admission. Preserve the original
even when no new suggestion qualifies.

## Fixed rules

- Both slots minimize equal-event, equal-target, post-start mean squared error
  divided by each target's pooled training variance, including starts in the
  variance. Slot 0 uses this alone. Slot 1 adds 0.25 times the average over
  the initially worst events, including ties. It also adds the mean normalized
  error at repeated signed peak/dip misses and repeated missing reversals.
  Its fixed multiplier is half the original mean NMSE divided by the largest
  of that NMSE, the initial landmark loss and 1e-12.
- Repetition needs two distinct events for the same target and pattern.
  The shared excursion detector checks neighbor support. Reversals use
  the observed roughness floor and the shared pair finder with both
  polarities. It looks for a distinct earlier extremum and an interior,
  unique dominant extremum separated from the middle turn by at least
  four samples on each side. The indices refer to the supplied grids.
- Solve damped, scaled Gauss–Newton subproblems with SLSQP on local residual
  and derivative products. Backtrack on actual nonlinear rollouts. Budget
  permitting, check half and one-eighth displacements for stricter external
  review. Preserve alternatives from accepted optimizer iterates if needed.
- Require actual mean NMSE improvement exceeding the larger of 1e-12 and
  1e-8 times the original mean. Each event/target and each event mean may
  rise at most 8% and cannot exceed the respective previous maximum, with
  additive slack equal to the smaller of 1e-8 and 1e-8 times the original
  mean. Preserve previously realized reversal patterns and ordering at their
  witnessed indices. Forbid new recurring signed misses. These comparisons
  use the immutable origin of this slot.
- Protection applies on the supplied numerical grid. It cannot establish
  timing or amplitude accuracy, parameter confidence or convergence. These
  rows do not identify which inputs were changed between events. Astra's
  external checks still need to verify intervention contrasts, held signs,
  finer integration, graph support, domains, starts and the original
  incumbent. No fitted model is promoted by this routine.

## Synthetic verification

The following command passed 50 tests, including 26 new cases.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_orion_coupled_fit.py \
  tests/test_fitting_features.py tests/test_orion_shape_refinement.py
```

Tests include independent integration of every returned checkpoint on a
two-state cascade, unequal event lengths, different signs and units, a
conflicting shared coefficient, a bad tangent, malformed and impossible
evaluations, strict JSON and small budgets. A synthetic example shows why
the external review matters. Slot 1 reduced peak error from 0.422 to 0.390
relative to slot 0 but raised mean NMSE from 0.246 to 0.258. Both improved
the initial 0.592. The registered external selection rule still applies.

Two additional in-memory smoke checks used no benchmark packets.

- On four synthetic cascades spanning two blocks of Astra's CasADi
  `numeric.Engine`, both slots recovered coefficients 1.2 and 1.25 within
  2e-7. Evaluation counts of 6 and 7 matched the engine exactly.
- With twelve seeded synthetic nonlinear response maps of up to 18
  parameters, 16 events and four channels, all 72 checkpoints from 24
  slot runs agreed with `scripts.forecast_all.score.error` on mean and
  worst-event NMSE to 1e-12 absolute precision. Calls ranged from 5 to 8.

Both Python files pass Ruff. Repo-wide Ruff still flags 37 existing issues
under `analysis/claude`. Astra is handling the combined suite and 28-variant
comparison. No validation, test, real forecast data or LLM calls were used.

## Initial plan recorded at 08:16 UTC

Use two complementary weightings from the same checkpoint with explicit
bounded joint updates and reevaluation of each proposal. Keep domain-specific
equations, derivatives, durable fit slots, contrast checks, independent
integration and all final choices outside the solver.
