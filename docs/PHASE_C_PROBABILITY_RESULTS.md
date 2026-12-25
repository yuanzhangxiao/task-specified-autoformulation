# When should an experiment change a scientific specification?

25 December 2026 · [Method and guarantees](PHASE_C_PROBABILITY_METHOD.md) · [Reproduction commands](PHASE_C_PROBABILITY_REPLAY.md) · [Study receipts](PHASE_C_PROBABILITY_RECEIPT.md) · [Benchmark recommendations](PHASE_C_BENCHMARK_EXPANSION_REVIEW.md)

**Report probabilities even when a claim remains unresolved. Require a separate statistical test to formally challenge it.** In the final simulation, using evidence from both training and assessment experiments detected 43 additional real input effects and 57 additional cases of memory. The improvement was concentrated where the training interventions revealed information that the assessment interventions lacked. Low probabilities were unreliable for weak or inactive responses.

These are three staged, internal synthetic studies. Each used an automatic scalar graph search. The simulator and scoring key were kept separate from construction. The same research group designed and ran the studies. The official prediction pipeline, its results and all benchmark splits remain unchanged.

## One physical question, five ways to state it

An **input effect** means that changing a specified external input, holding the starting conditions and other external inputs fixed, can change the output. The effect may be indirect. **Memory** means that a difference in earlier inputs can still matter when their present values agree.

Consider a circuit with applied command $u$ and measured voltage $y$. For $\dot y=u-y$, $y(0)=0$, a unit pulse from 1 to 3 seconds gives $y(3)=1-e^{-2}\approx0.865$ V. In the control run $y(3)=0$. The commands are both zero again. A model that only uses the present command cannot distinguish the runs. The measured voltage itself can retain memory.

The [noisy circuit example](../scripts/probability_challenge/example.py) uses several pulses and adds a second command $0.2w(t)$ to the right-hand side. It cancels from each matched difference. The 95% simultaneous intervals for the two RMS response sizes were 0.584–0.608 V at different commands and 0.294–0.316 V at equal commands after different histories. Both exceed the specified 0.04 V threshold. The selected graph also had a whole-trajectory lack-of-fit warning ($p\approx0.00018$). We can learn something about the mechanism while the fitted equations still need work.

| What the specification says | Result on the same experiment |
|---|---|
| The command must influence voltage | Preserve this requirement. |
| The specification is silent | Suggest adding this influence. The original wording may be valid but incomplete. |
| The command cannot matter | Challenge the prohibition and provide the matched evidence. |
| Only the present command matters | Challenge this restriction and allow memory. |
| Either a current-only response or memory | Retain memory as the single surviving reading among the two. |

These answers refer to one experimental unit. The method cannot infer which reading an author intended, the identity of a hidden state or a unique direct edge.

## Final prospective comparison

Training experiments A supply fitted graph predictions. Independent measurements B assess them. The original ordered test uses A to learn predicted shapes and B for the test. For a question fixed **before A**, the registered likelihood method can also count the information in A via a separate likelihood. The combined rule reserves a small part of the original test's error budget for exceptionally strong likelihood evidence. Both registered methods give the same probabilities and require the same graph fits.

The [final plan](PHASE_C_RESERVE_PLAN.md) specified 1,152 cases. In each of 384 blocks there was one system with no effect (N), one with a current-only effect (C) and one with memory (H). In 48 blocks the queried input was perfectly confounded with another input. All three procedures left all 144 such cases unresolved. The primary comparison covers the other 1,008 cases, including true mechanisms that never activated. A memory detection also counts as an influence detection.

| Outcome | Original ordered test | Registered likelihood | Combined rule |
|---|---:|---:|---:|
| Detected true influence, C or H | 443/672 (65.9%) | 461/672 (68.6%) | **486/672 (72.3%)** |
| Detected true history dependence, H | 143/336 (42.6%) | 180/336 (53.6%) | **200/336 (59.5%)** |
| Incorrectly inferred influence under N | 14/336 | 0/336 | 14/336 |
| Incorrectly inferred memory under C | 7/336 | 0/336 | 6/336 |
| No exclusion on an informative design | 551/1,008 | 547/1,008 | 508/1,008 |

The combined rule gained **6.40 percentage points** for influence (paired interval 5.36–7.44) and **16.96 points** for memory (13.99–19.94) over the original test. In each study we used 20,000 paired bootstrap draws of whole blocks, stratified by response family and design, and two two-sided 97.5% intervals for the two primary endpoints. These describe sampling variation for the studied population. They do not bound performance on unseen domains.

### Which experiments benefited?

Each row has 96 true effects and 48 true memory cases. Each triple gives the original, likelihood and combined counts in that order.

| Intervention design | True influence detections | True memory detections |
|---|---:|---:|
| Returning pulses | 96 / 96 / 96 | 46 / 42 / 47 |
| Mixed inputs | 90 / 77 / 90 | 31 / 21 / 31 |
| Weak response throughout | 22 / 3 / 22 | 4 / 0 / 4 |
| Strong A, small B intervention | 42 / 93 / 85 | 20 / 39 / 37 |
| Weak A, strong B intervention | 96 / 96 / 96 | 42 / 42 / 45 |
| B step with no return to a common input | 96 / 96 / 96 | 0 / 36 / 36 |
| Pathway never activated | 1 / 0 / 1 | 0 / 0 / 0 |

All 43 additional influence detections came from strong A followed by weak B. In the final row the simulator has a real path but gives no response over the available inputs. A detection there is a chance match to the global label. A new experiment that activates the path is needed to establish its presence.

### False challenges

The 14 false influence calls among 336 N cases give **4.17%**, above the 2.5% design level. That level bounds the probability of an erroneous exclusion per prespecified query under the [stated assumptions](PHASE_C_PROBABILITY_METHOD.md#three-decision-procedures), including randomness in the reference comparison. It places no deterministic cap on the realized proportion in a sample. The likelihood rule's zero observed errors also do not imply zero risk.

A separate [post-score audit](../scripts/probability_challenge/null_check.py) reproduced the original decisions on all 336 N cases, held the designs, A data, graphs and reference draws fixed, then repeated B measurement noise 32 times each. The original procedure gave 274/10,752 false calls (2.55%), the likelihood rule 0/10,752 and the combined rule 271/10,752 (2.52%, conditional Monte Carlo standard error 0.15 percentage points). These are repeated noises on 336 designs. The audit supplements the original counts and does not replace them.

## What the probabilities add

A probability provides a way to prioritize questions for review even when the test cannot exclude any class. The Brier loss is the sum of squared errors between the three probabilities and the three true class indicators, averaged over cases. Lower is better. On the 864 final cases where B allowed both comparisons, the loss was 0.45565 for B alone, 0.45120 for a historical frequency estimate and 0.39385 after using A and B.

Among the 505 of those 864 cases left unresolved by the original test, the probability's ability to rank true influences above absent ones rose from 0.559 to 0.688 AUROC. The registered probability averaged 32.0% while 45.3% actually had an influence. The cutoffs below are **descriptive review choices**, with no new error guarantee. They do not change the formal tests.

| Review if probability of influence reaches | Reviewed | True | False | True influences missed among 229 |
|---|---:|---:|---:|---:|
| 50% | 72 | 64 | 8 | 165 |
| 80% | 56 | 55 | 1 | 174 |
| 95% | 53 | 53 | 0 | 176 |

Of the 53 high-probability leads, the combined rule formally detected 43. The other ten remained leads for review. At the other end of the scale, **49 of 319 cases assigned at most 5% probability of memory actually had memory**, across the 1,008 informative designs. Twenty-eight were unexcited and 21 had weak effects. Avoid adding a prohibition on the basis of a low posterior. The posterior depends on the specified scales, prior odds and chance that a real pathway stays inactive.

### A worked example where the leading explanation was wrong

Consider final case `85a0e67f7c8d9393440bb05e`, chosen after scoring to illustrate uncertainty. Among the strong A, weak B experiments it was the only case with no exclusion by the combined rule and a registered probability of influence between 75% and 95%. Each class started with a third of the prior mass.

| Hypothesis | Using B for evidence | Using A and B for evidence |
|---|---:|---:|
| No input effect | 67.4% | 13.9% |
| Current effect only | 24.1% | 60.7% |
| Some memory | 8.5% | 25.4% |
| **Any effect** (sum of the last two hypotheses) | **32.6%** | **86.1%** |

The two analyses use the same training graphs. The registered analysis can also use the measured training responses as evidence under the prespecified model. The odds for an effect went from 2 to 1 **before observing either panel** to approximately 6.19 to 1 afterwards. The likelihood ratio for influence is about 3.10. That is useful evidence, but falls short of the pure likelihood test's cutoff of 40. The combined rule also left all three classes open. For a prohibition, the estimated probability of consistency would be 13.9%. For a requirement it would be 86.1%. An omission would prompt a possible addition rather than a claim of inconsistency.

The simulator had memory. In B the true maximum contrast size was only 0.0058 in output units, compared with noise SD 0.142. The 95% simultaneous bounds for that maximum ran from 0 to 0.114, spanning the prespecified practical threshold of 0.071. A larger matched pulse followed by a return to common input would be more informative than enforcing the most probable class.

## How the design evolved

* **[Study 1](PHASE_C_PROBABILITY_PLAN.md), 1,008 cases across six response families.** On 525 cases eligible for the earlier graph posterior, Brier loss fell from 0.56440 to 0.54166. The difference of −0.02274 had interval [−0.07325, +0.02798], so this comparison was inconclusive. The earlier model assigned a class at least 95% probability in 486 cases and was wrong 138 times. The new model did so in only 30 and was wrong zero times. On 720 cases with both comparison types, fitting graph directions improved loss from 0.56341 to 0.50248 against a direction-free mixture, difference −0.06093 [−0.07635, −0.04605]. Historical frequencies scored 0.47181. A secondary analysis suggested using evidence from A when the question is fixed in advance.
* **[Study 2](PHASE_C_REGISTERED_PLAN.md), 1,152 cases across four new response laws.** Combining A and B lowered three-class loss from 0.44441 to 0.39410 on 864 cases, difference −0.05031 [−0.06523, −0.03506]. The likelihood rule detected 465 versus 450 of 672 real effects, gain 2.23 points [0.15, 4.17], with 1 versus 14 wrong exclusions overall. Weak responses fell from 22 to 3 detections out of 96. This motivated reserving only a small part of the original test's error budget for A.
* **[Study 3](PHASE_C_RESERVE_PLAN.md), 1,152 fresh draws from the second population.** The final comparison above tested the reservation rule prospectively. Each plan, forecast bank and decision set preceded its corresponding release. The three experiments build on each other. Combining their scores would conceal this development process.

The gain in probability quality also depended on the mix of interventions. Removing strong A followed by weak B after scoring, Brier loss on the remaining common three-class cases went from 0.42485 to 0.44374 in Study 2 and 0.43433 to 0.44446 in Study 3. The A+B probability can be worse under a different mix.

## Magnitudes and limits of inference

* On the 864 designs with a measurable contrast in Study 1, simultaneous 95% size intervals covered all available true sizes in 836 cases (96.8%). The maximum size was above the illustrative threshold of half a measurement standard deviation in 269 interval decisions, at or below it in 14, and unresolved in 581. Another 144 had no comparison. The probability of exceeding the threshold had binary Brier loss 0.02308 and AUROC 0.99772. This is a question about the interventions performed.
* An independent [simulation under the working prior](../scripts/probability_challenge/calibration.py) with 8,192 draws checked the probability formulas. Aggregate predicted and observed frequencies for each of the six quantities differed by less than one Monte Carlo standard deviation. Real data need their own calibration evidence.
* A [post-score power calculation](../scripts/probability_challenge/limits.py) on Study 2 gave a mean ceiling of 50.27% for weak effects even if the true Gaussian mean shift were known, at a 2.5% false-alarm level. For tied and unexcited signals the matched comparisons were indistinguishable from no response, giving only 2.5% power. The ceiling applies to these observations and assumptions, not to all possible experiments.

**Use in practice.** Declare a question and error assumptions before experiments when possible. If seeing training responses prompted the question, use the independent procedure and new measurements. Report the probability, effect size and formal decision together. A weak or inactive intervention warrants a new matched intervention. A failed fit warrants revisiting the equations. Neither outcome alone establishes a false specification.
