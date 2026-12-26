# Predicting which observation equations deserve the same three slots

26 December 2026. A training-only diagnostic following the [process comparison](PHASE_C_PROCESS_EVIDENCE_PLAN.md) and [stationary control](PHASE_C_STATIONARY_CONTROL.md). The three original readout results, the development validation experience and the original screening ranks are known. The extra fits in the separate coverage study have not informed this design. The original selected models and validation forecasts cannot change. This is a development comparison on familiar data.

## Question

Would a cheap score that separates two types of observed changes have nominated a better equation within the existing mathematical library? Is a gain already achieved by removing the earlier quota of one choice per output transformation?

Use all nine public training packets. For every source and target pair with original observation slots, take the full existing list returned by `balance.shortlist`. Keep the same slot count for that pair in every ranking, even if the original screening missed a family. The extra study uses the original two starts for each equation in every ranking. We rank structure only.

## Rationale and rules

The new score is available for clean, scalar, common-preparation cases with the same stationary evidence as Orion and variation during both held and changing inputs. Use all successive intervals without crossing event boundaries. A constant response under constant input in a strictly increasing observation link supplies \(y_*\). At a held input the rate of the transformed observation involves the feedback alone. When the input moves, the additional transformed-input term can be measured after projecting off the feedback. This follows from

\[
 \Delta L(y) = \sum_j b_j\int [f_j(y_*)-f_j(y)]\,ds + c\Delta g(u)
\]

for fixed link \(L\), input transform \(g\), and increasing feedback terms \(f_j\). The mixed option uses level and cube with distinct nonnegative coefficients. This relation is exact under the model. The following quadrature and projections are ranking approximations.

* Use the existing output links and margins, feedback terms and input-width grid. For each link and feedback combination, estimate the nonnegative gains on held intervals by least squares with endpoint trapezoidal integration. Use intervals with unchanged supplied quantities. Require finite positive primary feedback and a stationary value in the permitted domain. This is a projection for ranking, with no fitted-model bounds imposed on its slopes.
* For each candidate input transform, fit the single signed coefficient of its increments by projecting the remaining discrepancies on changing intervals. Require a nonzero effect. Skip changes involving other simultaneous drivers. Divide each block's residual sum of squares by the sum of squared transformed output increments within that block. A block with no excitation cannot give a score.
* Use the maximum of the two relative errors. This protects each block separately. Minimize that score across the grid for each structure. Break ties by existing complexity, original screening error, and stable hypothesis key. Place unscored alternatives after scored ones. Fall back to the original list if no alternative is scoreable. Do not pass these projection coefficients to the optimizer.
* Compare the original ranking, the original pooled score without the output quota, and the two-block score without that quota. Report the individual block scores, original positions and results of all retained nominees. No adjustments to the rule or new candidate forms after seeing the extra fits.

Evaluate the best eligible **ordinary** training rollout NMSE of the nominees against all eligible equations in the same study. Compare free and equilibrium-constrained fitting separately. Count failed attempts. Include the scientific recovery findings. The best fit across all starts is a budget-specific reference, not a bound on the mathematical optimum. Report cases without nominees or without evidence separately. This comparison uses no new validation or test data. A more accurate approximation here alone cannot change the official method.
