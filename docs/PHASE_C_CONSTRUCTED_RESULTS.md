# Can a model challenge a requirement used in construction?

23 December 2026 · [Method and proofs](PHASE_C_CONSTRUCTED_METHOD.md) · [Reproduce or apply](PHASE_C_CONSTRUCTED_REPLAY.md) · [Registered plan](PHASE_C_CONSTRUCTED_PLAN.md) · [Receipts](PHASE_C_CONSTRUCTED_RECEIPT.md)

**Yes, if we set aside the requirement being tested.** On 288 previously unseen synthetic systems, the fitted graphs detected 126 of 192 real input effects and identified memory in 29 of 96 systems that had it. Measuring only the size of trajectory differences gave 107 and 22. Each procedure wrongly discarded the true explanation in three systems. The constructed graphs had no demonstrated advantage over a fixed collection of fitted equations.

This answers a question about evidence for an input's effect. It does not establish that a particular internal pathway, state or coefficient was recovered. We made no changes to the [28-task forecast evaluation](PHASE_C_FORMAL_TEST.md).

## One example from equations to a proposed revision

Suppose a specification says the current value of input $x_1$ suffices. Fit rival models before seeing the new responses. The highest-weight current-only and history-dependent models for system `c1f6a495972b39006fce14cd` were

$$
\begin{aligned}
\text{Current only}\quad &\dot w=1.11045v_2-w, \qquad y=y_0+w-0.50495v_1,\\
\text{History}\quad &\dot z=4(0.17056v_0-0.89079v_1+0.54190v_2-z), \qquad y=y_0+z .
\end{aligned}
$$

Both states start at zero. Time spans $[0,1]$ and $v_i$ divides the input by its maximum absolute value on training events. Inputs here start at zero. The first model can remember $x_2$. Only the second can remember **the queried input** $x_1$.

In assessment events 9 and 13, the other inputs followed identical histories. A pulse of $x_1$ ended at $t=12/28$. Immediately after the return, the current values agreed. The current-only models all predicted zero difference. The history models, averaged within their class using the earlier fit, predicted **−0.461**. The measured difference was **−0.323**. After scoring, the evaluator revealed the noise-free value **−0.489**.

The procedure used all 57 current and 116 history contrasts in this system. The observed comparison ranked first in both parts of the test. It proposed allowing history dependence. No one time point determined the decision. This is an illustrative success, chosen after scoring. The magnitude test also succeeded here.

## Blind comparison

Orion generated and scored five types of continuous systems independently of the constructor. The 240 standalone cases crossed dynamics, intervention designs, behavior classes and repetitions. Another 48 cases formed 24 pairs with different true behavior but identical observation laws on the supplied experiments. Each case had its own measurement draws. The unit of inference for uncertainty was the independent design block, giving **264 blocks**.

We fitted graphs on 3,444 training events, then locked their coefficients, uncertainties and ranking rules. Orion released observations for 4,608 independent assessment events. We committed one file containing all 3,456 decisions before seeing the key. Each system contributed one vote. Asking about a missing, forbidden or ambiguous effect on that system reuses the same evidence.

| Actual effect | All explanations remain | Effect established, memory open | Memory established | Total |
|---|---:|---:|---:|---:|
| None | 93 | 2 | 1 | 96 |
| Current only | 30 | 66 | 0 | 96 |
| Depends on history | 36 | 31 | 29 | 96 |
| **Total** | **159** | **99** | **30** | **288** |

The true behavior survived in 285 cases. **Only 30 decisions left a single class**, 29 correctly. The procedure cannot prove absence or exclude arbitrarily weak memory. On 23 of 24 indistinguishable pairs, both possible explanations survived on both members. In one paired case a true absence was wrongly excluded.

### Did the fitted pattern help?

The registered score gives one point for detecting a true effect and one more for identifying true memory. An error is counted separately. A true current effect called memory still earns one point and incurs one error. A method keeping all classes would make zero errors and earn zero points.

| Ranking or decision | Effects / 192 | Memory / 96 | Wrong exclusions / 288 | Points |
|---|---:|---:|---:|---:|
| **Automatically constructed graphs** | **126** | **29** | **3** | **155** |
| Magnitude alone | 107 | 22 | 3 | 129 |
| Broad fixed equations | 124 | 27 | 4 | 151 |
| Small fixed equations | 127 | 29 | 3 | 156 |
| Constructed with linear drives only | 124 | 28 | 1 | 152 |
| One constructed graph per class | 125 | 28 | 3 | 153 |
| All terms together per class | 123 | 26 | 6 | 149 |
| Equal mixture of constructed and broad | 125 | 28 | 4 | 153 |
| Whole-event permutations, constructed | 113 | 20 | 3 | 133 |
| Whole-event permutations, broad | 119 | 21 | 2 | 140 |
| Raw 95% probability cutoff, constructed | 90 | 34 | 2 | 124 |
| Raw 95% probability cutoff, broad | 145 | 53 | 41 | 198 |

There were two primary comparisons. The intervals are paired, two-sided 97.5% normal approximations clustered by design block, giving approximate 95% joint coverage by Bonferroni. Each interval concerns **additional correct points per system**. It is distinct from the per-query error bound.

| Graph ranking compared with | More / same / fewer points | Mean gain | Interval | Registered conclusion |
|---|---:|---:|---:|---|
| Magnitude alone | 23 / 263 / 2 | +0.0903 | [0.0422, 0.1384] | Fitted response patterns helped |
| Broad fixed equations | 6 / 277 / 5 | +0.0139 | [−0.0209, 0.0487] | Advantage unresolved |

The constructed procedure wrongly excluded no effect in **3/96** cases (3.125%) and current-only behavior in **0/96** cases. The registered upper-tail checks against 2.5% gave $p=0.432$ and $1.000$, respectively. Neither crossed 0.025. These checks have limited precision. The 2.5% protection follows from assumptions about the experiment and ranking, rather than the observed proportion. The remaining rows are descriptive. No best arm was selected after scoring.

### Where did the improvement arise?

| Design | Cases | True effects detected | True memory detected | Points with graphs | Points with magnitude |
|---|---:|---:|---:|---:|---:|
| Strong returning pulses | 60 | 40/40 | 19/20 | 59 | 60 |
| Sustained changes | 60 | 36/40 | 0/20 | 36 | 36 |
| Mixed interventions | 60 | 33/40 | 8/20 | 41 | 19 |
| Weak effects | 60 | 5/40 | 2/20 | 7 | 2 |
| Indistinguishable pairs | 48 | 12/32 | 0/16 | 12 | 12 |

Mixed interventions contributed **22 of 26** net additional points. A model can predict the signs and times at which small differences should align. The magnitude test treats all directions alike. In system `6b4456f45efea317ca1afe14` the magnitude test kept all three classes. The constructed models identified memory, as did the fixed banks. The absolute trajectory check warned about the fitted family, so the method withheld posterior probabilities. A useful predicted contrast can coexist with a poor absolute fit.

**How much information was available?** In 24 of 96 memory cases the inputs supplied no equal-current comparison after different histories. In 12 more the noise-free differences on these comparisons vanished. A diagnostic using the hidden mean only after scoring gave an upper limit of **32.00 expected** memory detections and **135.61 expected** effect detections for the specified contrasts and testing restrictions. The realized counts were 29 and 126. These are expected limits under an idealized known direction, not caps on a random count or an estimate of efficiency. Changing the experimental design could change the limits substantially.

### Why keep the probability separate?

The constructed models supplied all three classes on every case. On 150 cases the assessment residual was inconsistent with the span of the shortlisted models under the assumed noise. There were 72 cases missing a history comparison, including 12 also missing a current comparison. These warnings overlap. Only **108** cases met the criteria to display working probabilities.

* On that same subset the mean three-class Brier loss went from 0.745 before assessment to 0.713 after it. Equal thirds give 0.667 on every case. Lower is better.
* In 98 of the 108 the highest probability was at least 95%. The leading explanation was wrong **36 times**, including 33 predictions of no effect. In four cases the high-probability explanation fell outside the protected set.
* The probability-cutoff controls in the table use the unprotected weights even when the display would withhold them. They act in one direction only. A high weight for absence cannot exclude active effects under that policy. This explains why two wrong exclusions in that control can coexist with many wrong class predictions.

In system `009f7926bde44c60d6e6a7f8` the leading explanation was absence, the hidden truth was history dependence and the protected decision retained all three. Conversely, system `289d04a0150f6ab35df7e6c0` illustrates a false memory call by the protected procedure. The interface reports both kinds of failure.

## Does input naming or scale determine the chosen graphs?

We replayed graph selection after scoring using only the public training data and schedules. First we multiplied time by eight, each input by a different power of two and the measured output and its noise scale by four. All 2,592 retained term sets and their training scores were **identical** after changing units. We then rotated the input columns by one place and moved the query with its input. We compared the equations after restoring the original names and ignoring term order.

| Schedules of the queried input | Systems | Same set of nine graphs | Same leading graph |
|---|---:|---:|---:|
| Distinct from every other input | 276 | 276 | 276 |
| Exactly identical to another input on both panels | 12 | 3 | 4 |

On the 12 duplicated inputs, a term using one signal can be exchanged for the same term using its duplicate without changing the observed trajectory. The best training scores changed by less than $5\times10^{-11}$ across the entire replay. In all 12 cases the original protected decision retained every explanation. A ranking can give a different name to an equally good hypothesis even when the data contain no information to resolve it.

This is a post-study check of one rotation and one rescaling, with no new forecasts or rankings on assessment outcomes. It is evidence of stability for these changes. It does not prove invariance to arbitrary permutations, offsets, unit changes, datasets or random reference draws.

## Cost and scope

The primary search visited 355,235 nodes and considered 185,413 supports. It dropped 1,531 inactive or degenerate fits, leaving 183,882, and retained 2,592 for assessment. Every finite search completed within its declared limits. The top training models had one, two or three contributions in 5, 23 and 260 cases. They used at most three dynamic states and 223 used a nonlinear drive. The top graph need not be the true mechanism.

The average pre-assessment prediction loss was 2.625 squared noise units for constructed graphs, 1.918 for the broad bank, 2.709 for the small bank and 1.511 for the dense alternative. These are equally weighted system means over noisy post-start observations. Forecast accuracy and evidence about a single input are distinct objectives.

A post-scoring calculation replayed the training search to bound the expected cost of keeping only a few graphs. In 240/288 cases, three per active class cost at most 0.1 expected point under the full finite working distribution. One per class reached that bound on 120 cases. This checks compression within the nominated set only. The [derivation](PHASE_C_CONSTRUCTED_METHOD.md) states when that guarantee applies.

**Scope for the paper.** Construction can supply predictive alternatives that improve a statistical challenge to an input restriction. The experiment supports that result against magnitude alone. It provides no basis for claiming that graph search is necessary, that the model probabilities are reliable scientific confidence levels, or that the six specialized forecasting routes in the official study have been validated for these tests. A proposed change would need new independent events to evaluate its effect on future predictions.

The [replay instructions](PHASE_C_CONSTRUCTED_REPLAY.md) document the procedural blinding, shared filesystem and a validation-only floating-point tolerance. All original decisions and weights were preserved.
