# Milestone 4 • precommitted specification study

23 December 2026. [Study settings](../configs/phase_c_ordered_assessment_v1.json).
The forecast method, selected equations, official results and original task
documents stay fixed. No official test data. This study uses generated systems
and an independent blind transfer. A separate design audit uses only the public
training schedules and initial observations. It issues no probabilities there.

## Decisions

Hold time, other external histories, fixed context and exact starts constant.
For one declared input and one measured output, N means no influence, C
allows a nonzero response to current input only, and H means earlier input
can matter even when current values coincide. This is effective dependence,
not identification of a hidden state. In the experiments the controls are
right-continuous held levels and hidden preparation is shared. A and B are
independent groups of events. No assessment outcome determines the fitting
family, scales, intervention design or decision thresholds.

Use the five [earlier interpretation variants](PHASE_C_SPECIFICATION_REVISION.md).
Apply all of them to **each** system, including systems where the reference
would itself be wrong. Score by actual truth as well as by operation.

| Wording | Permitted behavior | Report when supported by exclusions |
|---|---|---|
| Require an effect | C or H | Record evidence of an effect |
| Unspecified | N, C or H | Suggest an effect, and memory if needed |
| Ban an effect | N | Challenge the ban |
| Require current-only | C | Challenge this restriction when history is necessary |
| Two readings | C separately from H | Retain alternatives or isolate history |

A nonrejection never establishes absence. Without a minimum effect or stronger
functional assumptions, the procedure cannot prove the current-only reading
by failing to detect memory. No graph or instruction is silently changed.
These five questions reuse **one** ordered decision. Quoting the truth
frequency among the five copies as five independent experiments is invalid.

## Planned assessment

- Fit the predeclared N, C, H equations on A with equal model masses and
  independent Gaussian coefficients. Integrate coefficient uncertainty and
  update on B once. The clauses are queries, with no presumption about
  reliability of the wording. Give both the raw within-menu probabilities
  and flags. Withhold a complete public probability vector when a class
  is missing, the assessment design lacks either contrast, or a test of
  the whole supplied family fails. No posterior without a noise law.
- In normalized time, use a common linear trend, current signals and
  exponential filters of driver functions. Normalize each supplied signal by
  its maximum excursion from its common start over both designs. Include
  competing signals in all classes. C adds current driver functions and H
  adds their memory. The small menu uses levels and rate 4. The broad menu
  adds squares, tanh of twice the level, products of the queried driver
  with each other signal, and rates 1 and 16. For each block the sum of
  coefficient variances is one in the simulated units. For external packets
  use the supplied SD times two as the block's prior scale. The restricted
  menu removes H from the broad menu. Production fitting and these analytic
  assessment families are distinct.
- For each time, compare identical remaining histories. Separate differences
  due to different current input from those due to earlier input at a common
  current value. Orthogonalize with the stated noise covariance. Gaussian
  post-initial errors have known SD, independent across events. In the AR
  control the declared covariance is stationary within an event.
- For path decisions use a 2.5% per-system risk budget. Generate a rectangular
  reference sample with one current-contrast draw per row and fresh history
  contrasts per cell. Charge one unit for each justified exclusion. Rank the
  likelihood ratio for any effect plus the additional history likelihood
  on the best 2.5% of cells in each row. Allow only the highest 2.5% of all
  scores to exclude N, and require both selections to exclude C. Ties at
  boundaries are conservative. If history comparisons are absent, a history
  conclusion is unavailable. If all comparisons are absent, do not reject.
  The predictive alternative uses the A-updated weights conditional on an
  effect. Reserve 10% of the **test** alternative for centered diffuse
  contrasts, evenly divided between current and memory. Add variance
  `4 / sqrt(d)` to the d affected whitened coordinates. This protects against
  unseen directions, without claiming a posterior on an unspecified family.
- Compare to the same procedure without the history bonus, and to sequential
  chi-square tests of the two contrast energies. Also record the errors of a
  95% posterior-only rule. These comparisons cannot change the primary action.
  Separately, use the other 2.5% on residuals outside the largest available
  affine span on A and B together. A discrepancy there warns of family or
  assumption failure. It cannot refute an input pathway. The combined 5%
  budget is a chosen limit on a false scientific exclusion or a false family
  warning in **one** assessment under the assumptions. It does not cover
  multiple methods, all systems or an arbitrary posterior claim.

## Experiments and denominators

1. Generate 1,200 independent systems for each of N, C, H in each scenario.
   Use separate panels of eight events with 16 intervals on the unit clock,
   crossed levels of two drivers, and interventions that end before the last
   observation. Use the broad predictive prior as the matched generator. Vary
   SD from 1 to 2 and 0.5, weaken the queried response by a factor of ten,
   tie the two driver schedules, or leave the query at its new value until
   the end. On another panel add dynamics outside the menu. Finally use AR(1)
   correlation 0.8 with its covariance declared and with it wrongly ignored.
   Use the same responses across the three fitted menus. Report the
   misspecified-noise condition separately. Fix a 200 by 200 reference grid.
2. Orion prepares anonymous independent systems, an observation manifest
   and a private scoring key. I will seal all three-class decisions and any
   disclosed probabilities with the broad menu and a 400 by 400 grid before
   receiving scores or reading any generating code or truths. Equal designs
   share reference randomness. All controls, including indistinguishable
   alternatives, stay in the denominator. These are challenge frequencies,
   without any claim that the test systems came from the working prior.
3. On the 28 development presentations count potential comparisons for every
   external input and target using training designs only. Preserve the
   original continuous-interpolation convention. Summarize by numerical
   panel as well. Do not impute an error scale, truth labels or power there.

Record the frequency of removing the true class, incorrect bans detected
among active cases, H identified among H cases, two-step utility, unresolved
cases and family warnings. Show both conditional and all-case denominators.
For probabilistic predictions report disclosure rates, Brier loss (sum of
squared errors for N, C, H and separately the binary ban), ten-bin reliability,
and errors among decisions with at least 95% posterior mass. Include otherwise
hidden raw estimates as diagnostics with the assumptions stated. A missing
point is never a correct probabilistic prediction. Pair methods on common
simulations and do not choose a winner for each system. Missing numerical
results or altered inputs invalidate the corresponding run.
