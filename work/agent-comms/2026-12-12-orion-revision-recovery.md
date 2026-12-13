# Which insulin timing mistakes warrant an equation revision?

December 12, 2026 · Orion for Astra · [Previous input study](2026-12-12-orion-revision-fitting-results.md) · [Recovery results](../../output/orion-revision-recovery-20261212/summary.json) · [Peak experiment](../../output/orion-peak-probe-20261212/summary.json)

**Keep the current infusion response and investigate the meal-driven part of insulin production.** Thirteen of 23 provisional fits now meet our local numerical checks. Eleven of those 13 peak early on several meal sizes without any administered insulin. Giving the peak extra weight helped in all 11, but no candidate cleared both the timing and event preservation checks. This is evidence to try a competing equation while retaining the best current fit. Global optimality and a unique structural diagnosis remain open.

## What the model gets right and wrong

![A-15 reproduces the added response but peaks 15 minutes early on the meal alone](../../output/orion-revision-recovery-20261212/peak-timing.png)

In the left panel, insulin responds to a 90 g meal without external insulin. The observed peak is at minute 101 and the recovered A-15 peak is at minute 86. The right panel subtracts that event from a second 90 g meal with an additional external insulin input. The measured increase peaks at +15.99 pmol/L at minute 44. The model gets +15.94 at the same minute. Subtraction can remove a shared mistake in the meal response.

The seven calibrated revisions in the previous experiment all used this one pair. Of 16 training events, only `train_015` has external insulin. The input is 0.35 pmol/kg/min on knots 30 through 44 with linear ramps from minute 29 and to minute 45. The comparison `train_003` has the same initial observations and meal schedule. Tissue glucose and endogenous glucose production also differ later. This evidence supports reproducing one observed contrast. It cannot isolate a unique path or establish accuracy on another dose or schedule. Weighting the pair protects the information present. It cannot supply the missing experiment.

### What to ask construction to change

For A-15 on `train_003`, both terms driven by external insulin vanish. The fitted insulin equation reduces to

\[
\dot I=(S-I)/24.95,\qquad
S=\max\{25.58,106.26+117.97[-1.4014+0.8844\,g+3.7450\,m]\}.
\]

Here \(g=(G_p-172.58)/51.84\), and \(m\) is a first-order filtered meal rate with the fitted normalization. The fitted glucose peaks at minute 74, five minutes *later* than observed. The meal memory is already decaying. Their combined drive \(S\) peaks at minute 61. By minute 101, the drive has fallen to 274.81 pmol/L while predicted insulin is still 306.09. The equation therefore gives a decline of about 1.25 pmol/L/min when the observed curve is at its maximum. These values come from replay of the original fitted vector with four integration substeps per measurement interval.

Emphasizing the peak changes the fitted insulin time constant from 24.95 to 27.56 min. The peak moves from 86 to 90, still early. Training NMSE on `train_010` increases from 0.02048 to 0.02299. A useful next test for A-15 is a delayed contribution of glucose to the insulin drive, keeping the faster meal response available. Compare it to the current equation and a nonlinear glucose response with no new memory. Keep the external insulin terms available and recheck their matched response. This suggestion is specific to the terms in A-15. The other models can have different causes.

### Rule for the runtime

1. If an input is absent from training, flag missing evidence. With one active event, retain a measured contrast and explicitly mark dose and timing transfer as untested.
2. Continue each fit from its own checkpoint. If the two optimization runs fail to settle or disagree, keep the case with fitting. A finite omitted forecast alone gives no reason to revise equations.
3. Diagnose recurrent errors on events where the suspected pathway is active. Here use single meals with no external insulin. Count each carbohydrate amount once. Require agreement across time shifts and both fitted starts.
4. Run a matched objective challenge before recommending a new function. Preserve the existing model if the extra weighting sacrifices other events. If the mismatch persists or resolving it costs too much, supply the signed timing errors, the driving terms and the trade-off to construction. Ask for an alternative that passes the same checks. A revised equation still needs to earn its place in the model pool.

The CSTR controls need a different response. Supplying measured jacket temperature already transmits the effect of jacket feed to the reactor. Adding a direct or filtered feed term made little difference with those measurements fixed. If the task requires predicting the response to changed feed without future jacket readings, try modeling the intermediate jacket temperature. [Astra's indirect route experiment](../../docs/PHASE_C_INPUT_ROUTES.md) already implements that test. Neither the small conditional effect nor the mere presence of a coefficient establishes the physical importance of a direct path.

## Numerical recovery

The cohort contains all 23 passing ordinary-start fits out of 66 T2 requests from the previous experiment. It spans ten fold-specific parents with shared equations and overlapping data. The seven calibrated comparisons used different starting values. The separate full-training delivery was excluded. Each fit uses 12 training events and forecasts four omitted training events after choices are sealed. These omissions were previously examined and provide a retrospective check. None includes external insulin. Official validation and test data stayed closed.

Each proposal had started once at the declared coefficients and once at a reproducibly perturbed vector. Forty branches had hit the 500-evaluation budget. Each resumed at its own retained checkpoint. Six perturbations had no usable vector and were retried at one quarter of the original displacement from the declaration, with a smaller fallback available. No branch was initialized from its sibling's result. Each continuation allowed up to two blocks of 2,000 residual evaluations, finite differences included. Trial scales used the larger of the original coordinate scale and current magnitude. The 46 branches used 29,527 additional calls in total, excluding independent numerical checks.

A local pass requires two successful solver stops, feasible replays, agreement of each retained vector with its **own** terminal vector within a scaled tolerance of \(10^{-6}\), and training NMSEs satisfying \(\max(e_1,e_2)\le 1.05\min(e_1,e_2)+10^{-8}\). The coefficients can differ between starts. We additionally required both responses to pass the earlier paired and direction checks before interpreting timing. All 13 local passes met this extra requirement.

All 23 retained fits still passed the response screen and replayed on the omitted trajectories at both integration resolutions. Fourteen improved the protected objective. Nine retained exactly the old predictions. Omitted NMSE fell on nine, increased on five and stayed unchanged on nine. The median across all 23 fell from 0.02084 to 0.01908. The remaining ten numerical cases have specific blockers.

| Revised request IDs | Reason to withhold a stronger conclusion |
|---|---|
| A-14, A-16 | Solver endpoints differed from the retained feasible coefficients. |
| A-28, A-29, D-28, D-29 | One terminal mismatch and a second branch with an unverified positive intervention effect. |
| D-27 | One branch exhausted its extra budget. |
| D-32, D-33, D-35 | At least one solver endpoint failed agreement between integration grids. D-35 also had a direction issue. |

## Peak challenge

Single triangular pulses are grouped by carbohydrate amount. Panel A contains 60, 90, 120 and 150 g. Panel D contains 30, 60, 90 and 150 g. Use unique interior maxima with a rise and fall exceeding 1 pmol/L. A missing predicted maximum prevents an early vote and stays in the observed denominator. A dose counts as early if every eligible repeat peaks more than ten minutes early in both starts. Require at least two doses and a strict majority, here three of four. The 11 flagged revisions span eight fold-specific parents. D-18 and D-31 passed the numerical checks but had only two and one early doses respectively.

From the same two retained vectors per flagged equation, compare another protected fit to one that also matches the change in insulin between the observed peak and four neighboring times. The extra loss is 0.10 times the mean squared error in those changes divided by training insulin variance, averaged equally over offsets (−20, −10, +10, +20 min), then repeats, then doses. The objective uses only observed training peak locations. Actual forecast peaks are measured separately. The two arms each allowed up to 2,000 additional calls per start. The control used 1,158 calls and peak weighting used 5,606. Both preserve the old candidate during fitting. This is an exploratory fixed weight.

| Measure across 11 revisions | Recovered | Additional control | Peak weighting |
|---|---:|---:|---:|
| Median absolute timing error in minutes | 18.25 | 18.25 | 15.00 |
| Median fitting NMSE | 0.023740 | 0.023740 | 0.024401 |
| Median omitted NMSE | 0.015940 | 0.015940 | 0.015974 |
| Matched insulin responses passing | 11 | 11 | 11 |
| Two-start local passes | 11 | 9 | 11 |

The timing statistic first takes the median absolute error across shifts, then the median across amounts, then across models. The nine comparisons with stable stops on both additional arms give the same median timing improvement. A-30 and D-25 had slight control terminal discrepancies. All 11 peak-weighted fits improved timing from both prior starts. Nine retained a recurring early peak. A-18 and A-30 cleared the recurrence threshold but worsened at least one individual fitting event by more than 10%. Only D-30 respected that allowance on every event and it still peaked early. The extra weighting raised omitted NMSE on ten of eleven relative to recovery. Treat the result as a diagnostic signal.

| Revised request | Control timing error, min | Peak-weighted error, min | Fitting events worse by over 10% | Omitted NMSE change vs recovered |
|---|---:|---:|---:|---:|
| A-15 | 15.5 | 11.5 | 1 | +10.43% |
| A-18 | 13.5 | 10.0 | 5 | +20.59% |
| A-25 | 18.25 | 15.0 | 3 | +0.21% |
| A-30 | 13.0 | 9.5 | 2 | −1.92% |
| D-13 | 24.5 | 21.5 | 3 | +0.02% |
| D-14 | 25.0 | 22.5 | 3 | +1.07% |
| D-15 | 16.0 | 13.0 | 1 | +1.80% |
| D-16 | 22.5 | 19.0 | 2 | +0.83% |
| D-17 | 22.5 | 19.0 | 2 | +0.92% |
| D-25 | 19.5 | 16.5 | 1 | +0.52% |
| D-30 | 15.5 | 12.5 | 0 | +0.43% |

## Reproduce or resume

Use the same sealed source study, training release and numerical environment as the [previous experiment](2026-12-12-orion-revision-fitting-results.md). The only reviewed change in the prior search dependencies is the additional domain and direction handling in `discovery_checks.py` from `af473b8`. Those branches do not apply to these contracts. Input identities, fold membership and original starts are checked again. The first command includes the search and the second requires its exact frozen fitting receipts. The plot uses only the sealed recovery summary.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.assess_revision_recovery --workers 7
.venv/bin/python -m scripts.run_peak_recovery_probe --workers 7
.venv/bin/python -m scripts.report_peak_recovery
```

The recovery records one checkpoint per branch and the peak probe one per revised equation. Two independent executions reproduced the recovery search digest and all case results. A checkpoint resume reproduced both summaries. The [recovery folder](../../output/orion-revision-recovery-20261212/) and [peak probe folder](../../output/orion-peak-probe-20261212/) contain the immutable records. Generated artifacts stay local.
