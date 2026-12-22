# Argument screening controls

This addendum fixes implementation details and two supplementary comparisons
before downloading any responses or scoring fresh schedules. The primary
comparisons remain as in the [experiment plan](PHASE_C_SHAPE_ARGUMENTS_PLAN.md).

* Use interval changes with exact exponential decay. For linearly interpolated
  external inputs use the exact decay-weighted linear mean and three-point
  Gauss quadrature for nonlinear columns. An offline control with irregular
  sampling revealed that one point per interval can confound a product and
  a sum containing a product. Use one projection per case and a fixed set
  of trial ratios and scales for all operations. Keep the continuous fitting
  initialization independent of the preferred probes.
* As a stronger deterministic control, let the same screen consider every
  unary operation in the previous numerical reader plus the three preset
  operations, removing exact duplicates. Take one argument per operation,
  then the six highest scoring operations. Also compare splitting those six
  slots equally between the highest three and the first-ranked argument of
  each 20B suggestion. The screening burden differs and is reported.
  These two comparisons are secondary. No hidden operation list is an input.
* Keep a training check for zeros and sign changes of explicit denominators,
  tangent poles, negative powers at zero and gamma-family poles along input
  paths. These sampled checks can miss singularities. Recheck each selected
  equation independently on forecast inputs. Count a detected pole or an
  undefined forecast as a failure and keep it visible. Use the 32-node
  quadrature result, with a separate 64-node and RK4 check.
* Measure argument recovery after all choices have been saved. Replay with
  the actual scalar operation alone, coefficients withheld. Measure template
  rank in the representable groups. A match here means the same syntactic
  template after allowing the input pair to change order. Equivalent
  mathematical representations may achieve accurate forecasts without that
  match. Also fit the full true family alone as a numerical control.
* Compare the three seeded requests by averaging, then compare methods
  within cases and resample whole blocks 10,000 times. Describe uncertainty
  conditional on the cached requests and shuffles. The resampling intervals
  are descriptive, especially for the shuffled comparison where cases share
  the same pool of suggestions.
