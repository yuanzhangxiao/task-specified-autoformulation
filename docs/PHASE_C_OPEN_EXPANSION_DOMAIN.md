# Checking denominators between observations

This sensitivity analysis was added **after** an independent integration
check flagged an unstable nominal forecast. Keep the original decisions
and scores in full. A finite score on a quadrature grid is insufficient
evidence that a proposed rate defines a solution.

For every candidate after profiling, inspect explicit division and the
cosine denominator of tangent. Use the training knots and the eight
integration nodes per interval already used by the fitter. If the divisor
is zero or changes sign inside a single interval, exclude this candidate
at its fitted parameters. No comparison can span different schedules.
For a continuous divisor, opposite signs certify a zero. A removable
singularity still needs a definition. A discontinuous divisor can trigger
a conservative rejection. Even numbers of crossings, tangencies, other
singular functions and unvisited inputs remain possible.

Apply the same check to the starting columns, the full fixed search
stream, the unary inventory, and both prompts. Keep the existing proposal
and optimizer budgets. Spend no replacement slot. Recompute the training
selection over surviving subsets and the same recorded block prefixes.
Report excluded profiles, changes to selected models and the new scores.
This replay isolates the effect of a validity filter. It does not charge
the small extra checking cost to the original time experiment. Freeze all
changes to the selected models before scoring the replay. Never select
between the two policies using a forecast score.
