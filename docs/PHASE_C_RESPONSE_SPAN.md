# Can reweighting the existing paths repair a response?

This is an additional, training-only diagnostic after the intervention experiments. The earlier four-coefficient check holds the rates and other coefficients fixed. Here the question is different. Can **any** constant weights on the driving signals of a scalar equation with fixed feedback reproduce a measured intervention? We observed a gap in the named example before implementing the general check. This diagnostic is separate from the decisions in that experiment.

## Scope

Require the **difference** system to be affine after algebraic substitution. Use verified differential systems with shared parameters, identical starts and aligned time grids with piecewise linear supplied inputs. Allow observed initial conditions, common initial values and common maps of observed initial values. Decline unknown or trajectory-specific initializers. A target may have self feedback. There must be no feedback from the target into the other dynamic variables driving it. The input pair, output, time interval and error budget come from the existing reversal screen, with no prescribed names or indices. The diagnostic also works when several supplied signals vary, provided starts are shared.

Expand the algebraic arguments until each signal in the target equation is a differential state or a supplied quantity. Use graph reachability from changed histories to remove only signals that must stay identical in both events. Retain all other columns, including very small or parallel columns. Any hidden driver responds according to its fitted upstream dynamics. Different initial states, changing upstream equations or a new nonlinear dependence require another calculation.

## Lower bound

Write the difference of the two target trajectories as \(d\) and denote the corresponding driver differences by \(s_j\). Hold the upstream system and feedback coefficient \(\alpha\) fixed. The reduced difference equation has the form
\[
 \dot d=\alpha d + \sum_j b_j s_j(t),\qquad d(0)=0 .
\]
An arbitrary shared intercept cancels. So does any additive function of signals and states unreachable from the changed histories. For example, if the two trajectories share the history of a state \(s\), then \(g(s)^2\) contributes zero difference. The product \(g(s)x\) can still affect the response to changes in \(x\). The code declines that product unless its multiplier is a fixed parameter expression. It also declines powers of a changing signal. This is a structural test on a restricted expression tree, with no test for numerical near-equality of internal states. Assigning each \(b_j\) an independent, unrestricted real value relaxes any sharing and sign restrictions. Form the unit responses \(\dot z_j=\alpha z_j+s_j(t)\) with zero initial values. Superposition gives \(d=Zb\) on the observation grid. This is also true of the RK4 difference system in real arithmetic.

For observed differences \(y\) over the original scoring interval, the smallest possible relative waveform RMSE in this relaxed family is
\[
 r_*=\frac{\|(I-P_Z)y\|_2}{\|y\|_2},
\]
where \(P_Z\) is the orthogonal projection onto the column space of \(Z\). Thus \(r_*\) above the allowed limit rules out **every** such reweighting for that fixed family and criterion. Below the limit there may be no feasible model under the other conditions. Revising a time constant is just one way to leave this family. The bound does not identify a correct causal mechanism or establish that one particular edit was necessary.

Compute a single augmented linear system for the driving differences and all unit responses. Independently use the matrix exponential and both RK4 resolutions. Verify that the sampled response multiplied by the fitted weights reconstructs the original paired prediction. For each recorded matrix, evaluate the Gram form of \([-y,Z]\) with exact rational arithmetic applied to the binary64 input numbers. A Schur complement eliminates each positive pivot. A zero pivot has a zero row in a positive semidefinite Gram matrix and costs nothing. This calculates the exact minimum ratio squared for those stored samples, without an SVD cutoff. The diagnostic reports disagreements and does not use an unresolved bound to prune. These are exact calculations on recorded responses, without interval enclosures of the underlying integration.

For \(m\) samples and \(k\) response columns, the least-squares check needs \(O(mk^2+k^3)\) arithmetic operations, after integration. The bit complexity of the rational calculation depends on input precision. The implementation caps the number of columns at 12 for that calculation. Failing the scope or size check means unresolved.

## Application and falsification

Evaluate every nominated original fit, the same-equation repair when available, and any accepted individual-level alternative. Reapply the diagnostic to the actual selected interventions of each fit. An accepted response whose independently recomputed relative error is below the claimed minimum would falsify the calculation. Use synthetic controls with unaffected forcing, shared nonlinear terms, coupled feedback, duplicated columns, altered units, a fixed gain error, and a lag mismatch. Do not use these bounds to modify the prior recommendations or read any omitted scores.
