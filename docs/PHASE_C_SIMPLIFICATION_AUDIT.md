# What is the cost of retaining a newly captured response?

Post-selection analysis for the [protected training rehearsal](PHASE_C_PROTECTED_REHEARSAL_PLAN.md).
The primary digest is `51402be85dee155ae1caea7885cdb51b0390a5fe6902db461502a3dc75449b60`.
The simpler choices kept the committed refits' successes, but gave up three
reversals seen in provisional equations. This observation prompted the
following diagnostic. It uses no new fitting, and cannot change a primary
recommendation.

## Question

At the equation selection step, what is the minimum cost of a candidate
that keeps the provisional lowest-error model's measured successes? Measure
costs **before** the remaining response is nominated. A different choice
might lead to a different refit or graph edit. No later gains can simply
be added to these counts.

## Rule

Use all variants and only their originally admissible checkpoints, including
the unchanged refit. Reconstruct the primary pool from its receipts. Let
\(b\) be the lowest-loss option, \(e_b\) its training NMSE. Keep exactly
the options \(q\) with \(e_q\le e_b+\max(10^{-4},0.05e_b)\). Inspect three
nested subsets with no weights estimated from the data.

1. Recover the actual simplest choice in that band.
2. Also require every captured reversal, correct sign and adequate
   intervention response at \(b\), and no new domain violation. Use the
   existing `fit_protection.lost_responses` check.
3. Also require every individual measured feature that passes at \(b\) to
   pass at \(q\), using the same timing, magnitude and end-level rules as
   in the primary run.

Use the original cost order in each subset, then error and stable order.
Verify that the first result agrees with the primary selection and that
all choices still belong to the admitted pool. Report the entire tradeoff
including newly missed and newly captured features relative to the simplest
choice. Keeping the best fit's successes need not keep every incidental
success of the simpler option.

## What is guaranteed

The best fit itself is feasible in every subset. Enumerating the cached
options gives the exact minimum in each subset under the specified cost
order. Tightening the conditions cannot lower the minimum lexicographic
cost. For \(n\) admitted checkpoints and \(m\) measured tests, the scan
takes \(O(nm)\) time given the reports, with \(O(m)\) working storage
if streamed in a second pass. This concerns only the fitted finite set.
It provides no bound on a new fit or on unseen trajectories.
