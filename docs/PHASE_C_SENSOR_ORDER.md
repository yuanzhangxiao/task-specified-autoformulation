# What would falsify a hidden-coordinate interpretation?

28 December 2026. This supplementary diagnostic was motivated by a synthetic example in which a change in the last bit of a simulated coordinate broke a tie and reversed the answer about exact monotone calibration. The nine-system choices and main analyses were already fixed. We had seen training and development forecast results and several matched simulations, but no new sensor outcomes. The [registered calibration and intervention comparisons](PHASE_C_MECHANISM_INTEGRATION_EVIDENCE.md) stay separate.

## Restricted question

Could a single, fixed coordinate of this fitted model represent a sensor, up to an unknown monotone observation function? Its scale may be unknown. A measurement of some combination of coordinates, a response with memory, or a different fitted model is a different hypothesis. No mechanism or physical unit is inferred just by passing this check.

Assume the coordinate at sample \(i\) lies in a closed finite interval \([l_i,r_i]\). The measured sensor level is \(s_i\). Define

\[
E_\uparrow=\inf_{x_i\in[l_i,r_i],\,g\text{ nondecreasing}}
               \max_i |s_i-g(x_i)|.
\]

**Proposition.** For finitely many observations and independent interval choices,

\[
E_\uparrow=\tfrac12\max_{r_i\le l_j}(s_i-s_j)_+ .
\]

Use zero if there is no comparable pair. A nonincreasing link has the analogous value with \(s\) replaced by \(-s\). Take the smaller of the two when polarity is unknown. Equal endpoints count as ordered. Identical point intervals force identical predicted readings.

**Proof.** Whenever \(r_i\le l_j\), every admissible \(x_i\) is at most \(x_j\). An error tolerance \(\epsilon\) therefore requires \(s_i-\epsilon\le s_j+\epsilon\). For sufficiency take the displayed radius and set
\[
t_j=\max\bigl(\{s_j-\epsilon\}\cup\{s_i-\epsilon:r_i\le l_j\}\bigr).
\]
Each \(t_j\) is within tolerance. These adjusted values preserve every forced ordering by transitivity. If \(t_i<t_j\), we must have \(l_i<r_j\). Group samples by distinct \(t\) values, in increasing order. For every earlier group and later group the gap from each earlier lower endpoint to each later upper endpoint is strictly positive. Choose a positive spacing smaller than the smallest such gap divided by the number of groups. In each group choose each \(x_i\) at its own lower endpoint or one spacing above the largest previously chosen coordinate, whichever is larger. These choices fit inside the intervals, since the total propagated spacing is smaller than any required gap. The assigned values now define a nondecreasing function on the selected finite set. Monotone interpolation extends it. This also proves attainment.

A sweep sorts upper and lower endpoints and retains the largest reading from all upper endpoints no greater than the current lower endpoint. It returns the optimum and a maximally contradictory pair in \(O(n\log n)\) time and \(O(n)\) memory. Integer arithmetic after clearing binary denominators suffices to compare observation gaps exactly. The running time counts arithmetic operations.

## Interpretation and sensitivity

Apply the test first with point coordinates at the registered numerical resolution. Repeat with intervals spanning both registered numerical trajectories, extending by one additional absolute mesh difference on both sides and a roundoff margin of 128 machine epsilons times the maximum absolute coordinate. Report the extremal observations, their locations, and the smallest required maximum error in sensor units and fractions of the sensor range. Report both directions.

The second choice is a **sensitivity analysis**. Two numerical integrations cannot supply a rigorous enclosure by themselves. If independently verified enclosures are available, the result gives a rigorous lower bound for any true trajectory they contain. The optimistic interval construction can vary the coordinate independently at every sample. An actual dynamical system has additional restrictions. Lack of a violation cannot certify a model. A small strictly positive radius is meaningful only relative to measurement and numerical accuracy. The fixed-trajectory result for least squares is reported separately.

### Numerical boundary

Each direction includes the exact rational radius. A positive error or fraction
of the range too small to round to a positive floating point value is stored as
null alongside its exact value. A constant sensor has no relative error.
Finite endpoints can define an interval wider than the largest representable
floating point number. In that case the width is unavailable and the order
test still uses the endpoints. A nonfinite endpoint causes an explicit error.
An independent review exposed these two extreme scales. Replaying the saved
panel with those reporting safeguards left all 18 assessments and the
interchangeable-stage control numerically unchanged.
