# Can a search miss a useful combination of proposed terms?

An exploratory follow-up to the [schedule comparison](PHASE_C_FAMILY_REPLICATION.md).
The motivating observation was that the three-visit search chose models
with the same scores for wide and wide plus 20B on all 48 simulated
draws. A useful combination could still have been missed. This diagnostic
keeps the earlier choices, reports and forecasts intact.

## Design before fitting

Use the same four anonymous sets of proposals and the same 12 sets of
ten training schedules per system. Keep all seven menus from the
schedule comparison. In this diagnostic, restrict new terms to functions
of supplied inputs. Keep the existing decay rate fixed and refit the
constant, the linear input gains and every selected gain jointly. This
restriction permits an exhaustive calculation. It excludes new feedback
from the output, which the previous experiment allowed. Use the same
training normalization, eight integration substeps per interval and
known initial value in every arm.

For each menu and each training set, compare two searches.

1. At each step choose the single addition giving the greatest decrease
   after refitting all gains. Keep earlier terms.
2. Search every subset of up to three terms. Also record the optimum
   for limits of one and two. Use the smaller model in ties within
   \(10^{-12}\) training NMSE and a fixed ordering for remaining ties.

Seal all choices before generating any new schedules for this comparison.
For each training seed \(s\), use 24 independent simulated schedules with
seed \(s+10000\), shared across the systems. Use the original rollout code
to score the selected models. Record equal-draw means and counts of lower,
tied and higher errors at the original comparison tolerance \(10^{-10}\).
Focus on the two nonlinear mechanisms. Keep the linear and product controls.
Do not alter benchmark decisions or issue new model requests.

The benefit of exhaustive over greedy search **within one menu** measures
the cost of irrevocable choices in this restricted problem. Comparing wide
plus 20B to wide **under exhaustive search** measures the additional
training fit available in the proposals at the stated size cap. The
independent schedules tell us whether that fit predicts better on new
inputs. Neither comparison establishes what a globally optimized feedback
model would achieve. The older experiment also imposed additional checks
on accepting a revision. A direct comparison with its error would combine
several changes.
