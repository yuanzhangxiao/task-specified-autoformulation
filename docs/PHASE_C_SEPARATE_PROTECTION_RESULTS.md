# What happens when we protect three kinds of trajectory error separately?

2 January 2027 · [Plan](PHASE_C_SEPARATE_PROTECTION_PLAN.md) · [Method](PHASE_C_SEPARATE_PROTECTION_METHOD.md) · [Reproduction](PHASE_C_SEPARATE_PROTECTION_REPLAY.md) · [All systems and equations](../output/orion-separate-protection-20270102/audit/catalog/README.md)

**Keep the earlier service as the reference.** Fitting with separate penalties changed 72 of 96 systems. One system improved materially and no system deteriorated materially on average, although 22 individual forecasts worsened materially. The strict decision rule retained only seven changes, all small. It discarded the largest gain. The separate checks are useful for diagnosis. The study gives insufficient evidence to make either new policy the default.

## What changed

The comparison holds each assignment's graph, coefficient coordinates, inherited safeguards and starting point fixed. It reopens the coefficients only when the training record qualifies. The same rules apply to every system and every repetition. The solver sees public training measurements. It never sees the new commands, their outcomes, the system's identity or family as selection features. The study used no new language-model calls and no official validation or test split.

With a clean common preparation, average trajectory error can cancel exactly when subtracting responses. Conversely, accurate averages can conceal inaccurate responses. The new method measures both, and also keeps track of peak sizes, directions, timing, competing extrema and quiet responses. It compares like clocks and repeats the comparison within matched initial conditions. The checks on individual trajectories, matched pairs, approved functional additions and the domains of the equations still apply. We denote whole-trajectory NMSE by L, matched intervention error by D and the six-feature loss by S.

| Label | Additional numerical work | Rule for replacing the incumbent |
|---|---|---|
| Previous (`prior`) | None | Keep the deployed service |
| Levels | Trajectory loss plus one quarter of paired response loss | Common checks |
| Joint | Levels objective plus one quarter of shape loss and the existing penalties | Common checks |
| Screen | Same exact joint finalists | Common and separate checks |
| Guided | Joint search with additional one-sided penalties for the separate measurements | Common checks |
| Strict (`protected`) | Same exact guided finalists | Common and separate checks |

Common checks include a strict improvement in the combined merit, no aggregate shape degradation beyond numerical tolerance, and limits on trajectory error. The strict check also requires no aggregate training NMSE increase above numerical precision. Component and event tolerances, the 95% timing set and discrete peak checks are specified in the [locked method](PHASE_C_SEPARATE_PROTECTION_METHOD.md). A previous success protected during training can still be lost on new inputs.

## New forecasts

Astra held the synthetic data and scores separately. We reused the locked services on 80 familiar systems and constructed the services for 16 unfamiliar systems from their public training packets after fixing the method. The latter had eight pairs of related systems. Every study used fresh input histories. The first three panels received strength, ordering and persistence designs. The unfamiliar panel received contrast and recovery designs. Each design crossed two command changes in four combinations.

Both submission bundles were authenticated in both orders before generating either set of reference curves. This is procedural blinding in a shared checkout. It supplies controlled development evidence. Neither reviewer is an independent human expert.

There were 1,088 distinct system–command combinations, 2,240 deliveries per policy and 13,440 total deliveries. Each of the first 48 systems had three assignments, averaged within system. Every scored delivery counts, including any use of an alternative equation. The 48, 24, eight and 16 systems are reported separately throughout. The first three labels match directories from earlier studies. Even the panel called `fresh` contains familiar systems.

### Mean forecast NMSE

| Systems | Previous | Levels | Joint | Screen | Guided | Strict |
|---|---:|---:|---:|---:|---:|---:|
| 48 familiar (`dev`) | 0.17525410 | 0.17633485 | 0.17121454 | 0.17525410 | 0.17528268 | 0.17540398 |
| 24 familiar (`fresh`) | 0.01380871 | 0.01373909 | 0.01372738 | 0.01380871 | 0.01381577 | 0.01380761 |
| 8 familiar (`transfer`) | 0.03398301 | 0.03378023 | 0.03090642 | 0.03398301 | 0.03378029 | 0.03398301 |
| 16 unfamiliar (`novel`) | 0.09435962 | 0.09489431 | 0.09436047 | 0.09435962 | 0.09456855 | 0.09460192 |

### Median across systems

| Systems | Previous | Levels | Joint | Screen | Guided | Strict |
|---|---:|---:|---:|---:|---:|---:|
| 48 | 0.010741 | 0.011176 | 0.011344 | 0.010741 | 0.010842 | 0.010741 |
| 24 | 0.003454 | 0.003549 | 0.003704 | 0.003454 | 0.003496 | 0.003441 |
| 8 | 0.015984 | 0.015948 | 0.014151 | 0.015984 | 0.015776 | 0.015984 |
| 16 | 0.020062 | 0.020424 | 0.020062 | 0.020062 | 0.020082 | 0.020062 |

Errors are post-start MSE divided by each output's population training variance including starts, then averaged equally over outputs, commands, designs, repetitions and systems. Numerical ties allow \(10^{-10}\max(1,|x|,|y|)\). A material change exceeds **both** 0.0001 and 5% of the comparator's error. Numerical differences, practical changes, and uncertainty across systems are distinct.

The table gives system counts of **better / worse / tied**, followed in parentheses by **materially better / materially worse**. In these comparisons the numerical ties also had exactly equal system scores.

| First policy compared with second | 48 | 24 | 8 | 16 |
|---|---:|---:|---:|---:|
| Strict vs previous | 1/2/45 (0/0) | 1/0/23 (0/0) | 0/0/8 (0/0) | 1/2/13 (0/0) |
| Strict vs joint | 20/12/16 (10/6) | 9/8/7 (3/2) | 1/4/3 (0/4) | 2/2/12 (0/0) |
| Screen vs joint | 19/11/18 (10/6) | 9/8/7 (3/2) | 1/4/3 (0/4) | 1/0/15 (0/0) |
| Strict vs guided | 17/17/14 (0/1) | 8/9/7 (0/0) | 1/6/1 (0/0) | 4/3/9 (0/0) |
| Strict vs screen | 1/2/45 (0/0) | 1/0/23 (0/0) | 0/0/8 (0/0) | 1/2/13 (0/0) |
| Guided vs joint | 22/16/10 (10/6) | 10/8/6 (3/2) | 3/4/1 (0/4) | 4/6/6 (0/0) |
| Levels vs previous | 10/14/24 (1/5) | 3/6/15 (1/0) | 2/0/6 (0/0) | 0/3/13 (0/2) |
| Strict vs levels | 15/11/22 (5/1) | 7/3/14 (0/1) | 0/2/6 (0/0) | 4/2/10 (2/0) |

The two primary comparisons use negative differences for improvement. The brackets show descriptive 2.5% and 97.5% quantiles of 20,000 whole-family resamples with the fixed seed. The eight separate systems instead use the range after deleting one system at a time.

| Systems | Strict minus previous | Strict minus joint |
|---|---:|---:|
| 48 | +0.00014987 [−0.0000266, +0.0004762] | +0.00418944 [−0.0006903, +0.0132106] |
| 24 | −0.00000110 [−0.0000033, 0] | +0.00008023 [−0.0001405, +0.0003762] |
| 8 | 0 [0, 0] | +0.00307659 [+0.0008655, +0.0035176] |
| 16 | +0.00024230 [−0.0003002, +0.0010271] | +0.00024144 [−0.0003002, +0.0010263] |

The joint method's lower mean on the 48 comes mainly from s40. Joint improved that difficult system from 2.51744 to 2.31305. Omit its family and the sign of strict minus joint reverses to −0.0000716. On the eight, joint improved four systems materially relative to previous without any material loss. Strict retained the previous equation on all eight. The 16 new systems include only one new joint selection, so they offer little evidence about how that optimizer performs after successful admission.

## What was protected and what was lost

The three fresh searches had the same opportunities. Of 192 assignments, six were outside the refit's scope (three tied analytical offsets and three protected-output or mesh restrictions), 32 already met the adequacy check, and 154 were invited. Ordinary admission changed 77 assignments for levels, 109 for joint and 143 for guided. With the separate screen, **no joint finalist passed** and only 13 assignments representing seven systems changed for guided. No alternative finalist replaced a vetoed ordinary winner.

All seven strict changes improved aggregate training NMSE, matched loss and shape loss. One training peak was newly captured in s03 and two in s43, repeated three times each. Across all four new panels strict and previous had identical capture, timely capture and quiet-response classifications on every compared cell. This is no evidence of a new forecasting gain in those discrete features. Some continuous measures changed.

### Did the new fitting penalties help on their own?

The following descriptive breakdown compares guided with the previous service, before adding the strict veto. This combines a new optimization and the ordinary checks. The registered comparison of guided with joint in the preceding table isolates the change of objective. The error of the mean curve is the squared across-command mean of the residual at each time, averaged over time. Paired error averages the two full intervention MSEs. The final column measures the absolute error in the size of the largest paired excursion in training SD units. Every system receives equal weight.

| Systems | Mean curve error, previous → guided | Paired error, previous → guided | Paired peak size error, previous → guided |
|---|---:|---:|---:|
| 48 | 0.128515 → 0.128608 | 0.101797 → 0.101617 | 0.181601 → 0.180238 |
| 24 | 0.010348 → 0.010363 | 0.007112 → 0.007097 | 0.077980 → 0.077815 |
| 8 | 0.029963 → 0.029764 | 0.0084381 → 0.0084375 | 0.071862 → 0.071931 |
| 16 | 0.082135 → 0.082413 | 0.026440 → 0.026250 | 0.137974 → 0.136187 |

Guided reduced paired error slightly on all four panels and increased the error in the mean curve on three. Joint also reduced paired error on all four panels. This pattern cannot establish an advantage from the extra penalties alone. On the 48, guided gained six timely paired captures and lost one relative to previous, among 2,178 informative paired traces. Joint gained 16 and lost nine. Those are repeated comparisons of output traces, including repetitions of the same command. They are dependent. On the 16, neither changed any paired capture or timing classification. The [familiar](../output/astra-separate-protection-20270102/ASSESSMENT.md) and [unfamiliar reports](../output/astra-protection-transfer-20270102/ASSESSMENT.md) also give continuous peak lags with explicit visibility denominators.

### How often did a forecast become materially worse?

Each entry below gives **material improvements / material deteriorations** relative to the previous service. Apply the threshold directly with previous as the denominator. These descriptive counts use all submitted curves. The system columns average over commands and repetitions before classification. The delivery columns classify each separately, so one command can appear three times on the 48.

| Systems | Deliveries per policy | Joint systems | Guided systems | Strict systems | Joint deliveries | Guided deliveries | Strict deliveries |
|---|---:|---:|---:|---:|---:|---:|---:|
| 48 | 1,728 | 6 / 10 | 1 / 0 | 0 / 0 | 273 / 304 | 19 / 19 | 3 / 9 |
| 24 | 288 | 2 / 3 | 0 / 0 | 0 / 0 | 33 / 45 | 0 / 3 | 0 / 0 |
| 8 | 96 | 4 / 0 | 0 / 0 | 0 / 0 | 25 / 6 | 0 / 0 | 0 / 0 |
| 16 | 128 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 2 | 0 / 0 | 0 / 0 |

Guided changed the mean error of 72 systems beyond numerical ties. Only s42 improved materially and none deteriorated materially. Individual deliveries still included 22 material losses. The move from joint to guided compressed both beneficial and adverse changes. The strict veto compressed them further. The near equality of the strict and previous means largely reflects how often strict retained the previous fit.

### Which systems passed the strict check?

| System | Previous NMSE | Strict NMSE | Change in mean curve error | Change in paired A | Change in paired B |
|---|---:|---:|---:|---:|---:|
| 48 · s03 | 0.996781 | 1.004387 | +0.008581 | −0.000334 | −0.003564 |
| 48 · s19 | 0.061815 | 0.061853 | +0.000098 | −0.000224 | −0.000013 |
| 48 · s43 | 0.150733 | 0.150282 | −0.000497 | −0.000481 | +0.000665 |
| 24 · s23 | 0.002798 | 0.002771 | −0.000026 | +0.0000005 | −0.0000018 |
| 16 · s08 | 0.171896 | 0.175676 | +0.003669 | +0.000403 | +0.000102 |
| 16 · s10 | 0.416452 | 0.414851 | −0.001414 | −0.000750 | 0 |
| 16 · s15 | 0.545648 | 0.547346 | +0.001572 | +0.000801 | −0.000296 |

Mean changes conditional on a strict replacement were +0.0023980 on the 48, −0.0000263 on the 24 and +0.0012923 on the 16. The four-command residual decomposes orthogonally into the mean, two main effects and the interaction. Paired A and B losses each include that interaction, so the last three columns cannot be added. The [six-policy ledger](../output/orion-separate-protection-20270102/audit/catalog/systems.csv) gives all four additive components separately.

None of the seven changes was material by system mean. At the individual command level, three distinct inputs worsened materially (s03 persistence slots 2 and 3, s43 ordering slot 2), and one improved materially (s03 ordering slot 2). Each occurred in all three assignments. The remaining panels had no material command changes versus previous. In particular, s03 reproduced the failure we wanted to prevent. Both measured intervention errors fell but the error shared across trajectories increased on new inputs. A training constraint alone cannot rule this out.

### Can a separate check catch a loss even when all three aggregates improve?

Yes. Of the finalists that passed the common checks, ten improved L, D and S together but violated a more detailed limit. That count represents just three systems. Each contributed two endpoints, and the first had three repetitions. The table gives the ordinary winner in each case. The levels comparison records a hypothetical veto because that policy used ordinary admission only.

| System and search | Training component | Previous | Allowed maximum | Fitted | New forecast NMSE, previous → fitted |
|---|---|---:|---:|---:|---:|
| [48 · s34](../output/orion-separate-protection-20270102/dev/jobs/s34/s0/case.json), levels | First output's squared magnitude error at level peaks | 0.00074791 | 0.00075539 | 0.00075553 | 0.009314 → 0.009335 |
| [8 · s04](../output/orion-separate-protection-20270102/transfer/jobs/s04/s0/case.json), joint | First output's mean curve error within matched starts | 0.00011665 | 0.00011782 | 0.00012455 | 0.001971 → 0.001831 |
| [16 · s16](../output/orion-protection-transfer-20270102/novel/jobs/s16/s0/case.json), guided | Second output's mean curve error across matching clocks | 0.00252310 | 0.00254833 | 0.00257623 | 0.079517 → 0.078510 |

For s04 the mean across all events on the same clock, one event-output error and one individual peak check also failed. Both actual vetoes caught measured training regressions, yet both prevented a lower mean forecast NMSE. The [checkpoint counts](../output/astra-separate-protection-20270102/TRADEOFF.md) and [unfamiliar panel counts](../output/astra-protection-transfer-20270102/TRADEOFF.md) keep the repeated attempts separate from deployed changes.

### Did the strict overall training NMSE check help?

The [supplemental breakdown](PHASE_C_SEPARATE_PROTECTION_DIAGNOSTIC.md) partitions the 130 times strict rejected the guided choice. For 118 of them, **only aggregate training NMSE** violated a separate limit. Another 11 failed that limit and at least one component. One failed only a component. The following counts are for assignments, with 88, 17, seven and six mean-only vetoes in panel order.

| Mean-only vetoes | Strict did better | Guided did better | Median training NMSE increase | Contribution to strict minus guided panel mean |
|---|---:|---:|---:|---:|
| 48 | 42 | 46 | 0.000002684 | +0.00012623 |
| 24 | 8 | 9 | 0.000001656 | −0.00000816 |
| 8 | 1 | 6 | 0.000003730 | +0.00020272 |
| 16 | 4 | 2 | 0.000001413 | −0.00002958 |

The rule prevented both gains and losses. Its only material assignment effects in this group were three repetitions of the same missed improvement on s42. The [grid check](PHASE_C_SEPARATE_PROTECTION_GRID.md) at 8, 16 and 32 RK4 substeps per interval preserved the sign of every selected fit's change in training NMSE. For the 118 cases even the largest shift from 8 to 32 was smaller than the original increase. This checks sensitivity to resolution at the fitted point. It does not test optimizer restarts.

There is a simple reason a small increase can accompany a larger response gain. Suppose two standardized trajectory errors at a given time are \(2h\) and \(2a\). Then the level loss is \(2a^2+2h^2\), and the response loss is \(4(a-h)^2\). Moving away from the level optimum \(h=0\) incurs a quadratic cost while improving response to first order. With \(a=0.1\) and \(h=0.0004\) the cost is \(3.2\times10^{-7}\), and the gain is \(3.1936\times10^{-4}\). This [synthetic control](../tests/test_separate_review_gates.py) illustrates the tension. It supplies no universal tolerance.

### s34 and s42

On [s34](../output/orion-separate-protection-20270102/audit/catalog/dev/s34.md) the protected method retained the certified previous model. The joint finalist violated limits on overall NMSE, mean trajectory, one input response and an individual peak error. Guided missed only overall NMSE, by about 0.00000254.

| Fit | Training NMSE | Training shape | New NMSE | New mean component | New A | New B |
|---|---:|---:|---:|---:|---:|---:|
| Previous and strict | 0.00239867 | 0.00095506 | 0.00931377 | 0.00860401 | 0.00127886 | 0.00204544 |
| Joint | 0.00240704 | 0.00078506 | 0.00855523 | 0.00795272 | 0.00107904 | 0.00174649 |
| Guided | 0.00240121 | 0.00088714 | 0.00913276 | 0.00843786 | 0.00124264 | 0.00200574 |

On these commands, joint reduced s34 error by 8.14% and guided by 1.94%. Joint lowered mean paired peak magnitude error from 0.03787 to 0.03441 training SD. All twelve paired peaks were already captured and timely. The [previous 7.64% deterioration](PHASE_C_BOUNDARY_PORTFOLIO_RESULTS.md) was on different commands and a different fitted endpoint. The starting vector was identical. The older continuation computed objective limits against an earlier guarded fit. This experiment computes the new objective limits against the actual starting service, while retaining inherited protections. All three s34 optimizations reached the 108-call budget. A pure change-of-input explanation for the reversal is unwarranted.

On [s42](../output/orion-separate-protection-20270102/audit/catalog/dev/s42.md), guided raised training NMSE from 0.01655833 to 0.01656534. Its forecast NMSE fell from 0.06277954 to 0.05813820. In the strength design all four deliveries per assignment moved from an alternate equation back to the primary, reducing NMSE from 0.0303961 to 0.0166366. That design accounted for 98.8% of the s42 gain and 78.8% of the full 48-system strict-minus-guided gap. Refitting and the switch of equation occurred together. The gain cannot be attributed solely to better parameters on a common provider.

## Domain and reproducibility checks

Previous and strict retained every previously certified primary, including s34, s37 and the transfer panel's s04. Among the seven changes, four boundary checks remained open, one involved an expression outside the plain-flow proof and two had no nonnegative obligation. None acquired a new global guarantee. A nominal public support flag does not identify a physical mechanism.

Across 13,440 deliveries, 156 required a different fitted ODE. None used a constant or persistence fallback. All substitutions were on the 48. Each policy needed 28 of 1,728 there except guided, which needed 16. Astra's [independent service check](../output/astra-separate-protection-20270102/SERVICE_CHECK.md) grouped rejected equation–command records across policies and repetitions. Twenty distinct s42 rejections were sensitive to mesh resolution. Two s11 rejections had strictly negative enclosures, including an upper bound of −0.00212199 on the first target at time 8.25. The rejected equation's domain failure is real. Each issued replacement passed.

For s11, four paired records per policy (two contrasts repeated twice) used different equations on histories still identical through 29 samples. The largest forecast difference on the common prefix was 0.286 training SD. A service may check the full supplied command before choosing a backup. A comparison across providers cannot be interpreted as the effect of changing a future input on an earlier state.

Astra reproduced the issued fixed-grid curves, and a second implementation integrated all 4,508 distinct served records with adaptive DOP853. The worst point discrepancy was 0.001056 training SD. For each command with issued error \(E\) and RMS displacement \(r\) in the same units, the change to its squared loss is bounded by \(2\sqrt{E}r+r^2\). Combining those bounds conservatively, canceling identical records, left the sign and material classification of all 768 system comparisons unchanged. This is a sensitivity check between the two numerical realizations, conditional on the provider. It does not bound the error of the exact solution or guarantee the same provider on a different mesh.

**Scope correction.** The timing penalty uses the maximum of a masked signed trace. If every sample is inside the window and all fitted signs oppose it, the maximum can be negative. The gap is then larger than the explicit zero option described in the methods note. This affects the search surrogate alone. Astra checked 1,716 level traces and 2,206 eligible prefixes in the public training packets. Every informative trace contained an outside point, so the zero option was present for every fit. The [regression example](../tests/test_separate_review_gates.py) records the edge case. Both the registered implementation and the decisions are unchanged.

For a future experiment, keep safety, sign, necessary-path and already successful response checks hard. Test whether a small tradeoff should be allowed by evaluating whole withheld training interventions, with the incumbent available. Separately evaluate a deterministic numerical refinement before switching to a backup. Neither change has been tried on these answers.
