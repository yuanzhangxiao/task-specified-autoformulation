# Can the unreduced equations represent the compact fit?

31 December 2026 · post hoc mathematical audit after all three scores

The original [comparison](PHASE_C_ROBUST_TRANSFER_PLAN.md) is complete.
The two largest changes in the compact versus direct comparison on the
fresh panel came from one process deletion and one case with no deletion.
This motivates a separate check. Keep all models, admissions and scores
fixed. Do not read forecasting requests, forecast errors or reference
trajectories in this check. No further optimization is allowed.

## Population and construction

For each study separately, use the training lock and the full set of
selected reductions of the compact policy. Keep every case in the
counts. Use the first shared direct slot's **declared equation** as the
unreduced family, even when the first fitted vector failed. Separately
report whether that family matches the larger model actually chosen
by the direct policy. Never assume the selected and attempted equations
coincide.

For a process deletion set only the missing process gain to zero. For a
state deletion disable every incident process in the same way. Leave
inert widths and absent-state starts at the first slot's legal seed
values. Transfer all surviving fitted gains, widths, state starts and
any added function coefficient in the original process order. Check
the declaration, legal bounds, identities of all surviving arguments,
and exact recovery of the smaller model and vector under deletion.
An unrepresentable map or inconsistent receipt must be reported.

With finite, defined rates this gives an invariant subsystem. After
deleting terms, the equations of the surviving coordinates are
identical with identical starts. If a hidden coordinate was removed,
the disabled incident terms leave it constant. Uniqueness then yields
the same measured trajectories while both solutions exist. A zero
coefficient is legal in the parameter box. A disconnected hidden state
may nevertheless violate the active-path gate.

## Independent checks

Re-evaluate the two fixed vectors on the training mesh and the original
coarse and fine integration checks. Compare every surviving state at
every training sample in solver coordinates. Require maximum discrepancy
no larger than 1e−10 times the larger of one and the maximum absolute
reference coordinate. Compare the losses using the same tolerance
relative to the larger of one and the compact loss. Record numerical
failure and active-path qualification separately. Report the number
of changed surviving coefficients compared with the larger winner
when comparable. No policy can use these transplanted vectors.

This is a representational check. It cannot establish that an optimizer
would find this point from the larger parameterization, that the removed
process was physically absent, that the inactive version would be
admissible under all scientific constraints, or that one term caused the
difference between two jointly refitted forecasts.
