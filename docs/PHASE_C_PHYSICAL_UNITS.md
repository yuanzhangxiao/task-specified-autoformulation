# Can this state represent a measured quantity in different units?

28 December 2026 · Optional follow-up to the [monotone observation check](PHASE_C_SENSOR_ORDER.md)

Calibration allowing an arbitrary offset can estimate a useful sensor even when its hidden coordinate fails as an absolute level. The original audit compared held-out calibration error with and without an offset. This page asks a different, worst-case question on the same readings. The primary results and these calibration scores were known before adding the check.

**Hypothesis.** One coordinate in a particular fitted model represents a particular measurement on the same absolute scale up to a positive change of units. A single \(c>0\) must work at every time in every matched event. There is no freedom to subtract a baseline, reverse polarity, change coordinates across events or calibrate on other outputs. This hypothesis is useful for a stock with an agreed zero. It can be inappropriate for a signed change or an instrument with unknown offset. It is an optional interpretation of the state, never a new binding requirement imposed on the benchmark.

## Exact decision and error floor

At sample \(i\), let the fitted coordinate lie in \([\ell_i,r_i]\), and let the reading be \(s_i\). With an allowed error at most \(e\) in measurement units, the reading interval must meet the scaled coordinate interval. This gives two inequalities
\[
  \ell_i c-s_i\le e,\qquad s_i-r_i c\le e .
\]
Each restricts the single gain to an interval, a half-line, the full line or the empty set. Intersect them with \(c>0\). This is necessary and sufficient under independent interval choices. It costs \(O(N)\) comparisons at a specified error budget. An impossible constant bound or two incompatible endpoints witness failure. A gain of zero is excluded even as a boundary case.

Without an error budget, the useful quantity is the least achievable worst error
\[
 e_*=\inf_{c>0}\max\left(0,\max_i\{\ell_i c-s_i,s_i-r_i c\}\right).
\]
The objective is the upper envelope of \(2N+1\) lines. Sort slopes, retaining the highest intercept per slope. Append in order, popping the last line if the next intersection precedes the start of the last segment. The remaining segments have increasing slopes and starting points. No deleted line can be strictly optimal on a nonempty interval. Over \(c\ge0\), a minimum occurs at zero or at the first breakpoint where the active slope changes from negative to nonnegative. The zero line prevents an unbounded decrease. This takes \(O(N\log N)\) comparisons and \(O(N)\) storage. The scan after sorting is linear since each line enters and leaves at most once. Count arithmetic operations here. Exact rational costs depend on the bit lengths.

A horizontal supporting line certifies the lower bound by itself. At a kink the two supporting lines straddle slope zero, so their convex combination gives a constant lower bound. At zero a positive slope can imply a nonattained infimum. Intersect the original constraints at \(e_*\) to decide attainment and return the permitted gain interval. Thus even equality with the computed floor has a definite answer under the stated assumptions. The implementation treats the recorded binary numbers exactly in this calculation.

## How to use the result

* Keep the formal verdict and the hypotheses offered by each fit unchanged. Use only previously identified participants for a named physical role. If the measured role is absent or the assignment is empty, retain an explicit unresolved status regardless of predictive accuracy.
* Check each coordinate over all events, both at the fixed trajectory and under the [same two-resolution allowance](PHASE_C_SENSOR_ORDER.md). Return the required error, gain interval and one or two extremal readings with event and sample positions. Without a supplied tolerance, report the floor and refrain from selecting a tolerance. A constant sensor carries no dynamic identification.
* If the scientist supplies an absolute error limit, distinguish compatibility at the fixed trajectory, compatibility only after allowing numerical variation, and incompatibility even with the allowance. When several participants qualify independently, the existential claim needs at least one common coordinate that works throughout. Report which coordinates remain. No reading from another role can substitute for a failed participant.
* The mesh allowance is a sensitivity analysis. It is not a rigorous enclosure. An incompatibility rules out a proposed units-only calibration at these fitted trajectories and assumptions. It cannot rule out a different refit, a shifted coordinate, a nonlinear observation model or the underlying physical process. Compatibility does not identify a unique physical state.

Run the diagnostic on all eligible participants of both construction conditions. Record all absent links and retain earlier alternatives without using their measurement scores for selection. No universally chosen acceptable error, new training stage, held-out forecast selection or test data enter the comparison.
