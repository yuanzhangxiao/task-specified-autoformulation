# Can the response improve without a loss on either event?

19 December 2026 · Supplementary training diagnostic. The initial exact-preservation comparison had already finished. The change in the exposed event's level error motivated this question. This diagnostic makes no new selection for any held-out event.

Apply the same calculation to every admitted exact repair on the original equations. Anchor all rates and nonlinear parameters at that repair. Use the existing jointly affine private block detector on the actual graph and rollouts. In the affine subspace, with \(x=(1,z)\) and \(z\) a change in those coefficients, each trajectory is a matrix times \(x\). Squared normalized losses are therefore quadratic forms. Keep the two individual nominated event losses separate.

Minimize \(t=\max(x^T A_1x,x^T A_2x)\) where the two forms are event losses divided by their original values plus the existing numerical tolerance. Include these necessary constraints \(x^TB_ix\le0\).

* The original limits on each event's target loss, target mean and pooled mean, with the standard numerical slack.
* The full response RMSE and error at the measured extremum limits for the nominated pair.

This deliberately omits several requirements including timing. Any proposed fit must pass the complete original tests, full rollout and exact preservation again. The diagnostic accepts a two-event improvement only when neither loss increases beyond the numerical tolerance. A negative result for this fixed subspace does not exclude a different choice of time constants, equations or other adjustable parameters.

For \(\alpha_1,\alpha_2\ge0\) summing to one and \(\beta_i\ge0\), define
\[
Q=\alpha_1 A_1+\alpha_2 A_2+\sum_i\beta_i B_i
 =\begin{pmatrix}c&b^\top\\b&H\end{pmatrix}.
\]
For feasible \(x\), \(t\ge x^T Q x\). If \(H\) is positive definite, completing the square gives \(t\ge c-b^TH^{-1}b\). A value above one excludes a non-worsening solution in this restricted problem. Seek the weights by numerical optimization. Check them independently by rational arithmetic on the stored binary64 matrices and weights. The bound concerns the recorded finite-grid quadratic model. It does not enclose roundoff in the creation of the matrices, numerical integration error or noise. Failure to obtain a separating bound and failure to exhibit a qualifying model leave the question open. No conclusion relies solely on a solver status.

## Protecting the other observed interventions

The first relaxation omitted the requirements on other input changes. Its proposed optimum for the named example lost three other comparisons and one level check at a numerical boundary. For a second pass add the required RMSE and extremum constraints on every previously adequate comparison of the target, and impose the weak direction inequality for every other previously correct sign. Keep the independently applied rollout guards. Do not infer a mechanism from success.

Use the average of all the forms as a small positive addition to the proposed dual weights when the Hessian otherwise lacks a positive pivot. Any nonnegative weights still give a valid bound after normalization. Include the full coefficient matrices and the weights in the record.

For a solution with both ratios below one, move partway from the admitted repair to the constrained optimum. Choose the midpoint between the first safe fraction (by convexity of the two ratios) and the optimum, leaving numerical margin. This avoids asking a replay to land exactly on several hard error limits. Replay once, then keep an existing admissible solution if it already meets the stronger requirement. Recompute predictions for all original omitted events with this procedure locked before the new readout, retaining every missing or failed event.
