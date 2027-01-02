# Can a repaired graph also guarantee nonnegative outputs?

2 January 2027 · [First repair study](PHASE_C_GRAPH_COMPLETION_RESULTS.md) · [Registered follow-up](PHASE_C_GUARDED_COMPLETION_PLAN.md)

**The constrained fits solved the sign problem on both systems. Neither qualified for deployment.** The best candidates exceeded at least two of the agreed training error limits. We kept the earlier models and all their checks. On another 288 new input schedules the original repairs retained their advantage, including beyond the training horizon. This experiment gives no estimate of how well the rejected equations would have forecast those schedules.

## The admission decision

We tested the same optional pass on all 168 assignments of the preceding study. Only six were eligible, the three repeats on each of two systems. We fitted each eligible family on full training and on the same three groups of complementary events. The rows below give the best fully fitted constrained alternative on each system. Results within each system repeated exactly. Each quantity had an upper bound of \(L+\max(0.0001,0.05L)\), where \(L\) is the error of the previously selected completion.

| Training NMSE | Earlier completion | Limit | Best certified alternative | Decision |
|---|---:|---:|---:|---|
| s34, mean and sole output | .00269827 | .00283319 | .00294766 | Fail |
| s34, worst event | .01458204 | .01531114 | .01742483 | Fail |
| s37, mean | .00449332 | .00471798 | .00473902 | Fail |
| s37, first output | .00017332 | .00027332 | .00039278 | Fail |
| s37, second output | .00881332 | .00925398 | .00908525 | Pass |
| s37, worst event | .01133092 | .01189747 | .01189140 | Pass |

The mean increases were 9.24% and 5.47% respectively. The alternatives passed the group comparisons against the restarted reference but performed worse on those groups than the prior completion. Their grouped errors were .03058 against .03031 for s34 and .03409 against .02445 for s37. The grouped comparisons are conditional on a parent and trigger derived from the full training set.

This bounded search tried 66 additional fits, with 3,123 sensitivity calls and 132 endpoint checks. The distinct work after reuse was 22 fits, 1,041 calls and 44 checks. No fit became unstable. The eligibility rules, conservative positive semidefinite constraint, coefficient caps and one start per eligible family limit the conclusions. Rejection here does not imply the absence of an equally accurate nonnegative model.

## What the sign guarantee covers

At a constrained coordinate's zero boundary we formed the **whole** polynomial rate as a quadratic form, retaining the constant axis. Positive semidefiniteness was checked exactly on the binary coefficients as stored. The condition ensures a nonnegative boundary derivative for every real argument. It is sufficient and can be too strong when arguments have their own restrictions.

The best s34 alternative kept the existing terms. The best s37 alternative dropped a linear source that could have either sign and had no constant offset. Both had finite solutions on finite horizons by the additional block-linearity check, given bounded continuous inputs and admissible starts. This result concerns the continuous equations. Numerical delivery still requires finite-value, sign and start checks.

A separate AI-agent audit checked all 39 full-training endpoints, covering 13 distinct choices, and independently re-integrated the two finalists and their incumbents. Its largest training NMSE discrepancy was below \(5.2\times10^{-10}\). The alternatives also stayed positive when replayed from the original 15 and five start/drive combinations that produced negative values in the earlier primaries. Minimum readings were \(6.79\times10^{-6}\) and \(2.93\times10^{-5}\) respectively. Those combinations are constructed counterexamples without observed outcomes. No accuracy is assigned to them.

## Why elimination timing matters even when a single term has the wrong sign

A separate calculation after scoring used only matched training records. With the first supplied signal zero, the repaired s34 equation in fitted units reduces to
\[
z'=-0.093127 B-0.202901z,\qquad
y'=0.120426z^2-(0.080971+0.053696 B^2+0.075448z^2)y,
\]
where \(B\) is the second supplied signal, \(s=t/0.3\) and \(y=P/0.88060436\). The direct forcing from changing \(B\) away from zero is nonpositive at the reference reading. The hidden state can contribute with the other sign.

For the change from training event 0 to 3, the earlier graph predicts zero difference throughout. At the observed peak, time 8.75, the direct term in the completed model contributes −0.012617 reading units and the changing hidden state contributes +0.124073. Together they give +0.111456 against +0.116879 measured. The comparison with the sign-reversed signal gives +0.114480 against +0.120000. A rule demanding that the direct term alone explain the observed direction would wrongly reject this combination.

For this calculation we subtracted the two scalar output equations. Each forcing difference was integrated separately with the same decay rate from the changed trajectory. For the two comparisons above the forcing splits exactly into \(-0.053696 B^2 y_0\) and \((0.120426-0.075448 y_0)(z_1^2-z_0^2)\), with \(0\) denoting the reference. This is an explanation conditional on fitted terms and coefficients. The observations alone do not identify a particular hidden quantity. Equations, component sums, and numerical checks are in `output/orion-completion-20270102/mechanism/README.md`.

## A separate prospective check on longer inputs

Astra, an independent AI agent, committed the schedules before releasing them. Both training archives were locked and replayed before the schedules were opened. We replayed all forecasts in reverse order and submitted them together before scoring. The training systems were familiar. No new language calls or official benchmark splits were used.

Each system received four matched commands extending 25% beyond the training horizon. Prediction MSE after the start was divided by the corresponding training population variance including the starts. Targets and events receive equal weight, with repeats averaged inside systems.

| Panel | Prior to repair | Grouped repair | Guarded service |
|---|---:|---:|---:|
| 48 systems, three repeats | .067186 | .055616 | .055616 |
| Same panel, original duration | .058275 | .047175 | .047175 |
| Same panel, extension only | .102829 | .089379 | .089379 |
| s34 alone, full duration | .256557 | .001280 | .001280 |
| s37 alone, full duration | .300252 | .000177 | .000177 |
| Other 24 systems, one fit | .009388 | .009388 | .009388 |

All 2,016 forecasts across three services used the primary. The guarded and grouped services were identical. Relative to the pre-repair service, the 17.22% gain on the 48-system panel came entirely from two systems. The median paired change was zero. A descriptive 95% interval resampling whole families for the mean difference was [−.02939, 0]. On the two panels together, 24 of 672 deliveries improved, representing eight distinct commands. The other 648 tied. No event, target, or assignment had a higher NMSE on the whole trajectory or either part. No paired response error, peak offset or direction deteriorated here. The first study's peak timing regressions remain part of the record.

Coverage limits matter. On the first panel only 500 of 576 deliveries carried a formal support flag, and 40 of 864 measured response contrasts still had reversed signs, counting repetitions. On the other panel 92 of 96 deliveries carried a flag, with two reversals among 144 contrasts. These flags pertain only to encoded requirements. No inference about the true physical mechanism follows.

## Independent exercise on eight unfamiliar systems

In a separate small check, Astra designed eight new synthetic systems after both methods were fixed. The deterministic constructor began from empty proposal lists with no language calls. Each case contained 12 training events and four new schedules. The two agents locked training and the schedules in sequence, then checked a single joint submission before the custodian generated the reference answers. A temporary storage failure interrupted one fit while writing a checkpoint. Resuming in place reproduced every completed decision. The same receipt checks then passed in reverse order.

All three policies gave byte-identical forecasts within every system. All 32 requests per policy used the supported primary. Mean NMSE was 0.064786 and median 0.076533. This establishes execution on these examples. There is no evidence here of incremental accuracy or of a successfully deployed sign safeguard. Seven systems had no detected obstruction, including the largest forecast error of 0.16562. The check tests a particular kind of impossibility and cannot certify accuracy.

The eighth case, s04 in this separate panel, illustrates why preserving other outputs is important. Its public rental-fleet example requires demand to affect loans, returns to affect the inspection queue and loans to affect that queue. The initial graph satisfies these three requirements. Yet it makes the fraction on loan independent of returns, contradicting five matched histories. The structural training lower bound is 0.09538, below the former threshold of 0.10. After scoring, grouping the new commands by the available input histories yields a lower bound of 0.05287 against the actual NMSE of 0.09661. The difference is not a forecast of achievable improvement.

The runtime tried 104 starts including three complementary training subsets. Its best full-data challenger reduced training NMSE from 0.23665 to 0.10862. The first output improved from 0.28923 to 0.00462 while the second worsened from 0.18408 to 0.21262, beyond 0.19328 allowed. Independently the family won just one of the three withheld groups. The pipeline retained the known limitation. No new forecast was scored for a rejected option. In future studies the most informative control would allow an alternate pathway to the failing output while explicitly preserving the second trajectory during optimization.

All per-system scores, the input commitments and verification commands are in `output/orion-completion-transfer-20270102/README.md`. These eight systems are separate from the 72 familiar systems above.

## Reproduction and use

The training code is fixed at `8becd99e`. The separate audit module reads the fitted endpoints after decisions have been sealed. An independent computation checked 51,294 numerical entries including both parts of every forecast against the released scores, with maximum absolute error below \(9\times10^{-16}\).

For one new public packet, run the following commands from the project environment. The training command prints the model identity, admission status, terms, and mathematical sign status. The prediction command records which primary or substitute actually supplied each curve. The sign result for a primary cannot be transferred to its substitutes.

```bash
python -m scripts.guarded_completion.single fit --packet "$PACKET" --request "$REQUEST" --root "$RUN"
python -m scripts.guarded_completion.single fit --packet "$PACKET" --request "$REQUEST" --root "$RUN" --verify
python -m scripts.guarded_completion.single predict --packet "$PACKET" --request "$REQUEST" \
  --root "$RUN" --pin "$PIN" --schedules "$INPUTS" --dest "$FORECAST"
```

The archived commands, receipts, and training tables for this follow-up are indexed in `output/orion-boundary-20270102/README.md`. Where continuous nonnegativity is a binding scientific requirement, label the earlier repaired models provisional and require a separate sign check before endorsement. The numerical service's backup behavior alone cannot justify that endorsement.
