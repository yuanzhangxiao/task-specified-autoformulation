# Could a different fit change the answer?

Training-only sensitivity check, 24 December 2026, added after seeing
separation sizes and training scores and before inspecting final Qwen
text or validation outcomes.

Vary the two parameters that were refitted. In the box of log gain and
log delay multiplier, move each coordinate toward its lower limit or upper
limit, or keep it fixed. Exclude staying at the center in both coordinates.
Move 1/128, 1/32, 1/8 and 1/2 of the way to each of these eight edges
or corners. Keep the original fitted point and at most 32 distinct new
forward simulations per non-equivalent family. Carry the same limits,
scales, integration checks and state domains throughout. No observations
enter the generation of these points beyond the existing training fit.
Do not use these simulations to nominate measurements, select a fit,
adjust validation forecasts or certify statistical uncertainty.

For each family retain sampled training fits that improve or fall within
the previous study's practical NMSE band of its own fitted point. Compare
the smallest and largest predicted scalar feature across retained points
on each side. If an originally higher prediction becomes lower by more
than the resolution guard for some such pair, report those coefficients
as a counterexample to stability. If all sampled predictions agree on
direction, this is evidence only on the finite grid. Never extrapolate it
to the full parameter box. A poor family can have similarly poor nearby
fits. Flag whether the two original family fits were themselves close by
the same NMSE rule. Use the coordinate control only with linked parameters.
Comparing two unrelated coefficient choices in identical equations would
introduce a misleading difference.
