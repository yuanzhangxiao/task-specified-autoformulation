# Prior sensitivity after the weak-effect control

23 December 2026. Secondary theory and fresh simulation, motivated by the
large probability errors in the first study. Unrelated to forecasting
selection. Retain all prior scores exactly as registered. No original
challenge records or official splits. [Settings](../configs/phase_c_ordered_scale_v1.json)

Hold the original crossed input schedule, the broad linear-in-coefficients
dynamics, the independent Gaussian error scale of one and equal N,C,H
masses fixed. Only the coefficient SD of the query-specific terms varies.
Keep a separate arbitrary distribution over SDs between 0.1 and 1 for C
and H. Integrate the coefficients. Enclose the likelihood extrema over
a continuous interval by bounding interpolation error in log variance.
Use those extrema to give lower and upper posterior probabilities for
each of the seven nonempty subsets of N,C,H. Choose the smallest set
whose lower mass reaches 95%, breaking ties by largest lower mass and
then fixed mask order. If the numerical upper bound on the worst-case
mass still reaches 95% for a smaller set, mark minimality as numerically undecided.
Always keep the conservative set. This 95% is a Bayesian guarantee
conditional on the specified collection of joint laws. It does not
replace the ordered exclusions or promise coverage for every fixed model.

On 1,200 fresh draws per class couple the underlying coefficient and error
draws at five generating scales. Assess the lower endpoint, geometric
midpoint and upper endpoint in range. The smaller 0.01 and larger 3 are
stress tests outside the range. Compare the robust rule to the same
smallest-set decision under unit SD, equal masses on 17 log-spaced SDs and
the data-generating SD supplied by an oracle. Do not use the oracle for
decisions. Report average three-class Brier loss for point probabilities,
exclusions overall and among narrowed sets, singleton errors, average
set size, uncertainty from changing the prior, and numerical precision.
A set of probabilities has no single Brier score. Compare the methods on
each scale, without choosing a method after learning which scale applied.
