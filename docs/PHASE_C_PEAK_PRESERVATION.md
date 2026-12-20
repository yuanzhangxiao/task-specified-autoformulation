# Preserving the dominant intervention during fitting

This is a development continuation of the [pulse experiment](PHASE_C_SHAPE_RESPONSE_PROTOCOL.md). Its omitted losses were already known. We saw a disabled revision, checked an almost tied positive and negative swing in the fitting data and tested the additional fitting steps on that fitting subset and one full fit. The following protocol was written before forecasting the other events with the additional fits.

## Why one large improvement can be rejected

Let $c_j$ denote an observed difference between two runs and $k$ the index maximizing $|c_j|$ after their inputs diverge. Compare $f_j=\widehat c_j/c_k$ to the measured normalized difference. Let $W$ be the contiguous window about $k$ where $c_j/c_k\geq 0.8$. The earlier rule checks the response size at $k$, the RMS of the errors, and, where previously achieved, the size, direction and window of the largest simulated change.

Write $P=\max_{j\in W} f_j$ and $B=\max(\max_{j\not\in W} f_j,\max_j(-f_j))$. Maxima cover only the post-divergence interval. Strictly satisfying $P>B$ guarantees that every absolute maximum has the right direction and occurs within the observed window. Otherwise an opposite swing can win by a very small difference and fail the discrete check. At a tie we still use the original first-index rule.

## Bounded continuation

* Use the original training data only. Select at most four coupled trials including the previous leading qualified trial if available. Also consider the leading trials by remaining defects, training NMSE and fewest lost comparisons. Prefer diverse chain lengths when filling remaining slots.
* Fit all parameters of each selected response with two successive least-squares runs, at most 24 evaluations each. Keep level and first-difference residuals, with half the earlier extremum weight. Use positive-part violations of the four tests. Move tolerance limits 10% inward and ask for 10% of the observed dominance margin up to 0.02. These are fitting preferences. A unique active maximum has the derivative of its active sample. At a tie use the first active index, then check the actual curve directly.
* Scale the hinge blocks by the square root of the number of active scalar observations and increase the coefficient from one to ten. A test the original parent failed gets a tenth of the weight. No requirement is relaxed during final checks. The finite penalty need not produce a feasible fit.
* Pool these candidates with the originals. Keep the original admission and preference order unchanged, including the signed comparisons, sampled domains and conservation of the other intervention responses at fixed stimulus. A strict improvement in aggregate training NMSE alone cannot justify an edit.
* Lock decisions and forecasts, then report the same full fits, four disjoint omission groups, and joint omissions. Score the entire original panel with previous forecasts retained wherever no candidate qualifies. Report reversals, failures and the number of additional fits.

The argument above is a deterministic property at the observed knots. It gives no confidence bound on noisy observations, uncertainty between samples or new interventions. No prescription of a target, forcing, target units, number of desired peaks, time, schedule identity or task name is supplied.
