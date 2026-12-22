# Two further stopping decisions for missed features

22 December 2026. Exploratory supplement to the
[prospective comparison](PHASE_C_FEATURE_REVISION_PLAN.md). We had seen some
first-round full-training fits, including a peak improved on one event with
lower error across several others. We had seen no omitted-event forecasts.
Keep the original policies intact and apply the same additional rules
everywhere. This is a development study.

## Can improvement on other events support a small change?

Start with the policy that examines all repeated groups and requires at least
one complete repair in the nominated group. It prefers coefficient refitting
to an equation change. Retain its winning coefficient refit if there is one.
For a proposed structural change, ask if the improvement in whole-trajectory
error survives deleting any one event from the average. Reject the edit if
this fails, without searching lower-ranked alternatives. Calculate this on both
replay grids. Write \(d_i\) for the incumbent NMSE minus candidate NMSE
on event \(i\), averaging all targets. Require at least two events and

\[
\frac{\sum_i d_i - \max_i d_i}{n-1} > 10^{-10}.
\]

The left side is the smallest mean improvement after any single deletion.
Deleting the largest contribution gives that minimum exactly in linear time.
This prevents a lone event from accounting for the entire improvement.
The coefficients stay fixed. It does not establish out-of-sample performance
or the necessity of a mechanism. The stricter two-repair rule and the
one-repair rule remain separate comparisons.

## Does more depth pay after a success?

Only after an accepted repair under this supplemental policy, allow one
additional pass over its remaining repeated misses. Recompute the ranking at
the new model and attempt coefficient refits for the first three groups at
most. Keep every prior commitment, including the intermediate pass, and
require another complete recovery on both grids. Apply the same protections
directly against the original incumbent to avoid compounding error allowances.
Allow no more terms, states, selectable input routes or adjustment to the
interpretation. No third pass. Report the extra cost and any regressions on
the omitted schedules alongside the original comparison.

A global stop after the first failed round is part of this design. The
comparison does not test larger libraries, arbitrary depth or optimality.
