# What can the trajectories rule out?

23 December 2026 · Phase C, Milestone 4 · [Algorithm](PHASE_C_ORDERED_ALGORITHM.tex) · [Theory](PHASE_C_ORDERED_THEORY.md) ·
[Prior sensitivity](PHASE_C_ORDERED_PRIOR.md) · [Reproduce the studies](PHASE_C_ORDERED_REPLAY.md)

**A fitted ODE can help challenge a scientific restriction even when its
own posterior probabilities are unreliable.** In the blind study, the
procedure challenged 75 of 96 wrong prohibitions and none of 48 valid ones.
It retained the true explanation in 143 of 144 cases. It singled out one
explanation in only 16. Giving those two numbers together matters.

This assessment concerns what a specification implies for an input and
an output. It does not recover author intent, prove the full graph or decide
whether to issue a forecast. We kept the frozen forecaster unchanged.
No official validation or test observations entered the study.

## 1. What the scientist would see

Suppose two events start identically and all other supplied signals
match. If the output differs when the queried input differs, a ban on
its influence is suspect. If the difference persists after the inputs
agree again, a purely current response is suspect too. This yields three
classes of possible behavior.

- **N** means no effect of changing this input alone.
- **C** means some effect, with only the current value relevant.
- **H** means past values can matter even at the same current value.
  The target itself can store that history. Evidence for H does not
  identify the number, name or physiological meaning of any latent states.

Orion created [144 anonymous systems](PHASE_C_ORION_ASSESSMENT.md), 48
per class. We fitted three equation families to one panel of events and
saved predictions before scoring a second panel. We sealed the
[answers](PHASE_C_ORDERED_BLIND_RECEIPT.md) before consulting the generator,
labels or scores. This was procedural blinding between agents sharing a
workspace. There were 126 independent design blocks, including 18 blocks
with two observationally indistinguishable explanations.

| True class | All three remain | C or H | H alone |
|---|---:|---:|---:|
| N | 48 | 0 | 0 |
| C | 9 | 38 | **1 wrong** |
| H | 12 | 21 | **15 correct** |
| **Total** | **69** | **59** | **16** |

The [five registered readings](PHASE_C_ORDERED_ASSESSMENT_PLAN.md)
of each case share these decisions. An unresolved statement stays open
and is accompanied by the alternatives and the diagnostic evidence.

| Specification | Result on the first blind study |
|---|---|
| Correct requirement for an effect | Supported 75/96. The remaining 21 were unresolved. No support in 48 no-effect systems. |
| Incomplete, no requirement about this input | Suggested an influence in 75/144. Of these 75, 16 also warranted investigating memory, including one error. |
| Incorrect prohibition | Challenged 75/96 and retained the correct class in 74 of those 75. Challenged 0/48 valid prohibitions. |
| Overly restrictive, current only | Challenged 15/48 true history effects. Also challenged 1/48 valid current-only specifications. |
| Ambiguous, current versus history | Selected history 16 times. Kept both readings 128 times, including 69 where no effect was also possible. |

These are five projections of the same 144 outcomes. A requirement for
a positive effect could itself be wrong. The method cannot reject it just
because a small effect went undetected. Without a lower bound on a
scientifically relevant effect, arbitrarily weak alternatives can give
almost the same observations as no effect.

### Why returning pulses matter

| Queried intervention | Effects found among active cases | History found among H cases |
|---|---:|---:|
| Strong pulse with return | 24/24 | 12/12 |
| Weak pulse with return | 15/24 | 3/12 |
| Sustained step | 24/24 | 0/12 |
| Indistinguishable current and history models, no return | 12/12 | 0/6 |
| Silent input or two drivers tied together | 0/12 | 0/6 |

In all 18 paired designs, the procedure kept both possible answers for
both members. An example is pair 122. A current-only equation uses
$q=u$. A history equation uses
$q=u+(1-u/u_{\rm step})r$ with $\dot r=k(u-r)$ and $r(0)=0$.
Every supplied input is zero until it steps to $u_{\rm step}$ and stays
there. Before the step, $r=0$. Afterward its multiplier vanishes. The two
equations agree on every supplied history. A return to zero after a
nonzero pulse would expose $r$. This is a concrete additional measurement
the analysis suggests. It was not added to the scored study.

### Two cases with a competing input

The plots use the largest isolated input difference available within
each case. The statistical decision uses the entire assessment panel.
Here $u$ is the queried input, $v$ the other input, and hidden starts
are zero. Listed equations are the generators revealed after scoring,
rounded for display.

**Memory detected** (`75e7537829eb3a475ae04c67`).

$$
\dot w=3.534(v-w),\quad \dot r=7.083(u-r),\quad
y=0.096+0.36v+0.54w+1.221r .
$$

At time 0.350 the input levels agree again, but the clean output difference
is $-1.279$. The history comparison ranked first out of 400. A separate
warning from the family check withheld the probability vector. A reliable
comparison can coexist with an inadequate fitted equation.

**False memory claim** (`effb12152d806e159b6a90fb`).

$$
\dot w=3.496(v-w),\qquad y=0.842+0.36v+0.54w+0.773u .
$$

Only $v$ has memory. The actual difference vanished at the return at
time 0.583. Noise placed the history statistic eighth out of 400, inside
the first ten. The fitted equations gave H a probability of 99.976%.
The family check raised no warning. This is the one lost truth in the
first blind study.

### How the new events changed the model odds

Case `23ed1f1f8667dc383da9ebcb` illustrates the difference between the
most likely explanation and a justified exclusion. The generator used
$\tanh u$ directly in the output. The other input had its own memory.
Among the fitted equations the mass on H went from 83.78% after fitting
to 27.44% after assessment. The log Bayes factor for H versus N or C
from the new events was $-2.614$, dividing the odds of H by 13.66.
The current-only explanation became the most probable one.

The ordered test retained **both C and H**. It challenged a prohibition
and suggested adding an influence if the role was unspecified. It left
the current-versus-history question unresolved. The history comparison
ranked 167th out of 400. The drop in the posterior probability of H was
insufficient to rule out an arbitrarily weak memory effect. The five
wordings and their odds for each example are in the interactive report.

## 2. Why fit equations at all?

The model supplies a predictive distribution for intervention differences.
The rank test uses that distribution to decide which patterns to emphasize.
A comparison that only measures the size of all differences can spend
power in directions the equation predicts are irrelevant.

| Method | Effects / 96 | History / 48 | Truth excluded / 144 |
|---|---:|---:|---:|
| Size of differences alone | 67 | 12 | 2 |
| Fitted, no extra weight for history | 75 | 15 | 1 |
| Fitted, joint allocation | 75 | 15 | 1 |
| 95% posterior threshold alone | 82 | 35 | 26 |

In a controlled simulation with the correctly specified prior and independent
Gaussian errors, the broader family gave the following results.

| Method | Effects / 2,400 | History / 1,200 | Truth excluded / 3,600 | Mean reward |
|---|---:|---:|---:|---:|
| Size alone | 1,040 | 74 | 45 | 0.3094 |
| Fitted, no extra weight | 2,009 | 351 | 52 | 0.6556 |
| Fitted, joint allocation | 2,004 | 358 | 54 | 0.6561 |
| 95% posterior threshold alone | 2,007 | 457 | 11 | 0.6844 |

Reward counts one point for a correctly established influence and a
second for correctly detecting memory. We report errors separately.
Compared with size alone, the joint rule gained 0.3467 points per case
(paired standard error 0.0082) in the simulation and 0.0764 (0.0245)
in the blind study, accounting for the paired designs. Compared with
the fitted rule without the bonus the gains were 0.00056 (0.00180)
and exactly zero. **We found evidence for using fitted predictions.
The incremental value of the history bonus is unestablished.** The
posterior-only rule can be effective under a matched prior. It lacks
the fixed-system protection, as its transfer errors illustrate.

### What the guarantee covers

At the prespecified 2.5% level the chance of dropping the true class
across the five readings of **one** input-output pair is at most 2.5%,
given matched preparation, an exogenous design and a valid observation
law. This holds even with poor fitted alternatives. A separate warning
on residuals outside the available equation span uses another 2.5% when
the true mean lies in that span. Under both sets of assumptions the
union bound is 5%. Neither 2.5% nor 5% is an empirical accuracy estimate.
The guarantee does not cover a scan over many pairs, method selection
after scoring or repeated looks without adjustment.

For the matched simulation the scientific rule lost 30/1,200 N truths
and 24/1,200 C truths. Pointwise exact 95% binomial intervals are
1.69–3.55% and 1.29–2.96%. By construction H is never dropped.
The residual check warned in 79/3,600. Either outcome occurred in
129/3,600. We report observed counts for Orion’s heterogeneous challenge
sets without treating repeated measurements as independent trials.

The [joint allocation proof](PHASE_C_ORDERED_THEORY.md) derives the
optimal finite-table rule under the fitted alternative with fixed row
and global capacities. With exact rankings or symmetric tie breaking,
its expected reward is at least 75.51% (200 rows) or 82.23% (400 rows)
of the best rule with the same information and conditional constraints.
The bound concerns the assumed mixture and averages over the randomized
reference draws. It is silent about the detection rate on an unseen
physical system. The numerical comparison in this study withholds boundary
ties. A second likelihood calculation reproduced all **240,768** compared
rank decisions. This arithmetic check is distinct from a proof in
floating-point arithmetic.

## 3. Separating three reasons for uncertainty

### The experiment may lack information

These nine conditions use 1,200 draws per true class. The same data enter
the three choices of equation family within a condition. The last two
rows deliberately use the same observations and differ only in the
assumed covariance. Thus 32,400 system-condition records are not
32,400 independent draws.

| Broad family | Effects / 2,400 | Memory / 1,200 | Truth lost / 3,600 | All open / 3,600 | Raw Brier |
|---|---:|---:|---:|---:|---:|
| Matched | 2,004 | 358 | 54 | 1,566 | 0.2627 |
| Half the noise | 2,343 | 825 | 44 | 1,233 | 0.0865 |
| Twice the noise | 1,203 | 99 | 51 | 2,376 | 0.4748 |
| One tenth the effect | 95 | 9 | 29 | 3,484 | 1.0894 |
| Drivers identical | 0 | 0 | 0 | 3,600 | 0.6026 |
| Input never returns | 2,172 | 0 | 36 | 1,392 | 0.2630 |
| Dynamics outside family | 2,240 | 668 | 61 | 1,333 | 0.2252 |
| Known correlation | 1,648 | 256 | 60 | 1,922 | 0.3032 |
| Incorrect independence assumption | 1,988 | 555 | **903** | 1,042 | 0.8586 |

An oracle given the true mean difference in whitened coordinates could
detect at most **90.24%** of active effects and **38.32%** of true history
effects on average in the matched simulation, using these comparisons
and conditional limits. Observed rates were 83.50% and 29.83%. With
tenfold weaker effects the ceilings fell to **7.97% and 3.73%**. Observed
rates fell to 3.96% and 0.75%. The ceilings use information available only
to the evaluator. They explain why additional fitting cannot guarantee
recovery from a fixed design.

### The fitted family may be incomplete

| Fitted family on the same matched simulations | Effects / 2,400 | History / 1,200 | Family warnings / 3,600 | Issued probabilities / 3,600 |
|---|---:|---:|---:|---:|
| Broad, containing the generator | 2,004 | 358 | 79 | 3,521 |
| Levels and one decay rate | 1,652 | 307 | 1,410 | 2,190 |
| Broad, removing all queried memory | 1,943 | 81 | 169 | 0 |

The third fit cannot assign a meaningful probability to H. The rank test
still reserves a small share of its alternative for unexplained contrast
directions. Its 81 detections indicate a need to consider memory without
discovering the missing equation. Only 111/1,200 H systems triggered the
residual warning in that fit. Passing the residual check is weak evidence
of family completeness. The stronger detection in the separate
outside-family scenario reflects a different signal and cannot be
attributed to fitting a poorer family.

### The posterior can be overconfident

The three-class Brier loss is the sum of squared errors between the
probability vector and the one-hot truth, averaged over systems.
The binary version below concerns the event that the input matters.
Smaller is better. The calibration gap averages the absolute difference
between confidence in the leading class and its observed accuracy in
ten equal-width bins, weighted by bin counts. It is descriptive.

| Predictions | Cases | Three-class Brier | Binary Brier | Calibration gap | Leading class wrong among predictions at least 95% confident |
|---|---:|---:|---:|---:|---:|
| Matched, all raw | 3,600 | 0.2627 | 0.0520 | 0.0072 | 26/871 |
| Matched, issued | 3,521 | 0.2616 | 0.0512 | 0.0085 | 25/850 |
| First blind, all raw | 144 | 0.5640 | 0.1039 | 0.2720 | 32/108 |
| First blind, issued | 58 | 0.3531 | 0.0969 | 0.2057 | **8/43** |
| Weak effects, all raw | 3,600 | 1.0894 | 0.4953 | 0.5131 | 618/984 |
| Weak effects, issued | 3,520 | 1.0916 | 0.4965 | 0.5141 | **608/970** |

In the first study 72 lacked a matched history comparison. A family
warning withheld another 14 vectors, leaving 58. Even among these,
five assigned the truth less than 1%. The raw and issued denominators
differ. In the matched simulation, updating on the assessment events
lowered the all-case Brier loss from 0.3879 to 0.2627. In the transfer
cases it fell from 0.6806 to 0.5640. Improvement need not imply calibration.

## 4. Can we work without a known time correlation?

We registered a [second experiment](PHASE_C_ORDERED_EXCHANGE_PLAN.md)
after observing the cost of ignoring correlation. Its
[separate blind submission](PHASE_C_ORDERED_EXCHANGE_RECEIPT.md)
covered 192 fresh systems under each of five measurement laws.
The 960 records are paired within systems. This method exchanges complete
matched events while respecting which times have equal current inputs.
It uses the equation predictions to rank assignments. It withholds
scientific probabilities because marginal standard deviations do not
supply a likelihood.

| Noise law | Truth lost, exchange / 192 | Truth lost, assume independence / 192 | Effects found, exchange / 128 | History found, exchange / 64 |
|---|---:|---:|---:|---:|
| Independent Gaussian | 4 | 2 | 96 | 39 |
| Correlated Gaussian | 3 | 60 | 74 | 33 |
| Heavy tails | 1 | 49 | 73 | 34 |
| Nonstationary | 2 | 38 | 85 | 34 |
| Error distribution changes with exposure | 22 | 53 | 84 | 39 |

Under the four compatible laws, exchanging events kept **758/768**
true classes, compared with **619/768** under the independence calculation.
The price was fewer detected effects (328 versus 425 of 512) and memory
responses (140 versus 188 of 256). The second rule incorrectly challenged
91/256 true bans and made 124/512 false memory claims. Corresponding
counts for exchange were 4/256 and 7/512. These errors can overlap.

- Each of the four compatible laws gave 64/64 detections of strong effects
  and 32/32 detections of strong history. For weak correlated signals the
  same counts were 10/64 and 1/32.
- Removing the memory bonus changed 2/768 decisions. Replacing integrated
  coefficient uncertainty with fitted means changed 20/768 and kept
  760/768 true classes. Neither control establishes that a more elaborate
  score works better on this sample.
- Under the deliberate violation the mean was zero and each point retained
  its stated standard deviation. Exposure changed dependence and skewness.
  The exchange rule challenged **13/64 valid bans** and made **19/128
  false memory claims**. The guarantee requires interchangeable errors.
- A separate local simulation with 3,600 fresh systems per condition also
  found 41 lost truths versus 876 when temporal correlation of 0.8 was
  ignored. All four local laws and their controls are exported.

## 5. Can we protect against an incorrect effect-size prior?

Our [last registered study](PHASE_C_ORDERED_SCALE_PLAN.md) used 3,600
new systems, each measured at five coupled scales. Assume equal class
masses and correctly specified dynamics and independent Gaussian errors.
Let the coefficient SD for the queried terms have *any* distribution
between 0.1 and 1 within each active class. For each of seven nonempty
class sets, bound its smallest posterior probability over those priors.
Choose a smallest set certified to have at least 95% probability throughout.
The [proof](PHASE_C_ORDERED_PRIOR.md) gives a conditional prior-predictive
guarantee even given that a singleton was issued. It requires the prior
class and population model. It does not guarantee coverage for each
fixed system.

| True scale | Wrong exclusions, assume SD 1 | Wrong exclusions, mixture of 17 SDs | Wrong exclusions, any prior in range | Cases narrowed under any prior | Cases narrowed with true scale supplied |
|---|---:|---:|---:|---:|---:|
| 0.10 | 1,245 | 3 | 0 | **1** | 1 |
| 0.316 | 583 | 4 | 0 | 157 | 592 |
| 1.00 | 25 | 8 | 0 | 1,394 | 3,105 |
| 0.01, outside | 1,370 | 3 | 0 | 0 | 0 |
| 3.00, outside | 48 | 50 | 0 | 2,333 | 3,599 |

Each row has 3,600 systems. At scale 0.1 a fixed SD of 1 gave 1,028
singleton answers, **635 wrong**. The robust calculation gave no singleton
in any condition. A simple mixture performed well in several conditions
but has no uniform guarantee over the entire prior class. Do not pick
a rule retrospectively using the unknown generating scale. Neither stress
test extends the guarantee beyond its specified range.

The worst observed numerical gap in the lower probability was 0.000370,
within the 0.0005 discretization bound. The minimum cardinality was
numerically resolved on 17,999 of 18,000 records. In the remaining case
we kept the conservative set.

## 6. What carries over to the 28 variants?

We authenticated all training records against the frozen method and used
only the schedules, roles, context and exact starts for this audit. We
never used later target values to find convenient times. Each external
input and each target define one query. Variants can share observations.

| Count | All 28 variants | One per numerical panel |
|---|---:|---:|
| Training events | 408 | 216 |
| Input and target queries | 72 | 40 |
| Exact comparison available | 24 | 12 |
| At least 40 whole-event assignments for influence | 16 | 8 |
| At least 40 such assignments for memory | 12 | 6 |

These are upper limits on opportunities **before** reserving events
for fitting. A nonrandomized 2.5% permutation test needs at least 40
assignments. Ties or a weak effect can still prevent rejection.

- **T2-easy.** Matching the supplied auxiliary histories as well as starts
  leaves no isolated insulin administration comparison. The earlier
  numerical repair answers a broader forecasting question.
- **T2-hard.** The insulin comparison for each target has just two
  whole-event assignments even with all training events. Many time samples
  from that pair do not create new independent interventions.
- **CSTR-hard.** The three inputs each have 120 assignments for testing
  influence on temperature. Only the two temperature inputs allow 120
  for memory under the whole-group return rule. Feed concentration has
  only one for memory.

All 28 formal specifications leave the measurement law unspecified.
We did not infer a noise level from model residuals, assume exchangeability,
attach a confidence value to an unsupported comparison, or use this
diagnostic to suppress a forecast. The controlled results support a
qualified method for assessing **input use and memory**. They do not
yet establish general performance on arbitrary graph clauses or
natural-language specifications. The official test remains sealed.
