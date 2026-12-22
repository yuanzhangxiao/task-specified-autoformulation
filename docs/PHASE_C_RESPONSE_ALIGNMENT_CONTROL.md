# Can steering the optimizer away from inadmissible fits help?

Secondary diagnostic on the same developmental training suite. Protocol
written on 22 December 2026 after the initial [protected rehearsal](PHASE_C_PROTECTED_REHEARSAL_PLAN.md)
and before running this comparison. The primary selections are sealed
under digest `51402be85dee155ae1caea7885cdb51b0390a5fe6902db461502a3dc75449b60`.

## Motivation and hypothesis

The current response fitter allows a small local deterioration in each
event and output. The final policy imposes an additional condition that
no target's worst event gets worse beyond roundoff. An option can therefore
pass both response tests while failing its final checks. We observed this
on five presentations in the primary study. A local optimization rule
that respects the final limits earlier might find a different point. There
is no assurance of a feasible point in any one family.

## Fixed comparison

- Compare all variants at the simplified choice. Carry forward all previous
  committed checkpoints. Use the exact public numerical event and output
  order, initial conditions, role contracts and primary resolution settings.
- Compare the two solvers on the same proposed slots, with the same variable
  subsets, parameterization, initialization, time scales, response and
  models. The primary run determines how many opportunities are available,
  including early stopping. Include unchanged variants. Never add an
  alternative solely because one solver failed.
- Give the aligned solver the committed numerical limits during fitting.
  Cap each slot at 36 objective and Jacobian requests and three adjudicated
  checkpoints. Keep the same success tests on both grids, magnitude, timing,
  event and output, intervention and sign protections. Preserve the same
  refit-first and local complexity preferences. Record actual expenditure,
  check the final result using an independent integrator and retain
  explicit failures.
- The primary endpoint is conversion of the nominated contrast without
  losing an earlier success. Also report whether the two solvers select
  different winners, actual NMSE, matched failure categories and effort.
  A case for which the primary solver stopped after a successful refit
  offers only those refit slots to the comparison solver. This control is
  conditional on the primary shortlist. Neither arm gets the union of both
  solvers' checkpoints.
- This is solver development with a testable hypothesis raised by the same
  training results. No inference of out-of-sample improvement, optimality
  or structural impossibility is licensed by these counts. Do not choose
  between the two solvers per variant. The primary study remains the
  recommendation for this run.
