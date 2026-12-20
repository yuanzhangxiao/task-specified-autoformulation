# A prospective check of the training-only choice on new synthetic commands

20 December 2026. This is a follow-up on two development oscillators.
Previous fits and the errors on the original four development requests
were known before this plan. Input-only schedules below are new, with
no observed response used to choose a protocol. No official validation
or test rows enter the study.

## Question and comparison

Does using omissions to **select a method**, then fitting to all observations,
improve forecasts for a new intervention? Keep all eight training records
per system for the deployed model. The four available full-budget policies
are the original bounded feedback fit, continued fitting, broad revision
and staged revision. Use the [already specified
choice](PHASE_C_FAMILY_DIAGNOSTIC_PLAN.md) with the same six rounds,
two trials and 180-call cap per revision or continued fit.

* Compare the smallest full training error to the smallest worst mean
  across the two internal partitions. Report all four policy errors.
* Check choosing a stopping round instead of always using all six as
  a secondary analysis. It may pick an earlier fit. The budget is still
  charged for the entire search.
* The driver, initial values, feedback graph and solver interfaces are the
  same on both systems. If an internal group has no eligible fit, label
  the comparison unavailable. Keep the full-data forecasts. Do not drop a
  command because it might be difficult.
* This is a paired check of a policy on two deliberately different,
  previously studied simulators. Sampling more schedules improves the
  estimate for those two generators, without increasing the number of
  independent systems.

## New schedules

Use one fixed random seed, 260620, with an independent deterministic
stream for each of four shapes. In each shape create eight requests with
alternating signs. Use the median initial input and initial measured output
of the training records. Normalize time to one typical training horizon.
Use the common training grid, and 30–95% of the observed input range
on the chosen side of the starting input. Draw all other shape parameters
uniformly over the following intervals.

| Shape | Parameters in units of a training duration |
|---|---|
| Single triangular pulse | Center 0.20–0.75, half width 0.05–0.18 |
| Sustained change | Onset 0.02–0.35, ramp length 0.04–0.20 |
| Two opposite triangular pulses | Centers 0.18–0.37 and 0.60–0.81, common half width 0.07–0.11 |
| Periodic change | 0.5–2.5 cycles, phase zero |

Store the input requests and all fitted models before new responses can
be generated. Use the synthetic generators only in the scoring code.
Check each generator against its original training packet. The primary
new-command score is the mean across all 32 trajectories of the
post-start mean squared error normalized by the training variance. Also
report shape-wise and per-event losses, paired wins, failures and
numerical review flags. Do not tune the rule using any of these results.
