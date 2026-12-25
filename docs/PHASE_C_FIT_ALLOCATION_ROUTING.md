# Does fitting feedback help choose *which* system gets a schedule?

This prospective secondary analysis leaves the [primary comparison](PHASE_C_FIT_ALLOCATION_PLAN.md)
and its [frozen policies](PHASE_C_FIT_ALLOCATION_METHOD.md) unchanged.
Define it before inspecting new proposal replies or forecast scores.
A policy might outperform 18/6 merely because it spends more of its
budget on the guided search for almost everyone. A change in average
allocation alone does not demonstrate the value of feedback.

## A matched comparison

A schedule is the ordered list of numerical counts in each six-fit
block, with the remainder paid to the guided search. For each learned
policy, enumerate **all leaves** of its frozen tree. Run each leaf
without consulting its branch tests. Reuse the original paid numerical
profiles from that system, keeping the same 24 distinct fit charges per
policy, candidate order, incumbent selection and gain refit. Keep the
forecast of every leaf. Confirm that the leaf chosen online reproduces
its original fit ledger, parameters and forecast. Lock these additional
predictions before scoring. Repeat for the policy that protects the
first 18 numerical fits. Analyze L and LF separately.

Fix a seed. Write \(a_i\) for the schedule the policy chose using system
\(i\)'s training data. Write \(Y_i(a)\) for its eventual forecast NMSE
under schedule \(a\). Randomly permute the chosen schedules across
systems, keeping each system's own Qwen replies and fitted outcomes.
If \(p_a\) is the observed fraction using schedule \(a\), the expected
loss under this exchange is exactly

\[
L_{\rm mix}=\frac{1}{n}\sum_i\sum_a p_aY_i(a).
\]

Indeed, a recipient gets each donor's schedule with probability \(1/n\).
Every permutation preserves all schedule counts. Equivalently,

\[
L_{\rm online}-L_{\rm mix}
=\frac{1}{2n^2}\sum_{i,j}\left[
Y_i(a_i)+Y_j(a_j)-Y_i(a_j)-Y_j(a_i)\right].
\]

A negative number favors how the rule matched schedules to systems.
Subtracting the loss of fixed 18/6 from both sides gives a decomposition
of the original comparison into matching and average schedule mix.
Compute the same diagnostic on internal utility and realized parameter
trials. Each schedule uses 24 fits. Their parameter evaluation counts
can differ. The exchange is a diagnostic that uses other tasks'
training-time decisions. It is not an extra deployment policy.

## Units and uncertainty

Use the new single-output panels only. Average the two seed-specific
contrasts. Permute over all new simulations, then separately within each
simulation group as a sensitivity analysis, and separately over the new
devices. Within a comparison use the same permutation for both seeds.
Calculate expectations exactly. For simulations use the same 10,000
system-level stratified bootstrap samples as in the main comparison,
recomputing the schedule proportions within each draw. Show the small
device comparison descriptively. No null of exchangeability is assumed
and no permutation p-value is claimed. These secondary contrasts do
not change which policy was designated primary.
