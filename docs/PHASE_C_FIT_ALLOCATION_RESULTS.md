# How should we spend 24 candidate fits?

**Recommendation for this constructor.** Use the hybrid from the first
round. Give the numerical search four places in each round and allow
Qwen to prioritize up to two additional candidates. Keep the numerical
checks, the simpler-model preference and the common fit budget. The
adaptive policy beat a late switch to a separate branch. It showed no
forecast advantage over this simpler hybrid from the start. The four
ordinary slots and two optional nominations were inherited from the
previous experiment. Their ratio remains a design choice. This study
optimized when to advance each search with those slots held fixed.

This is a comparison of research variants on fresh systems. The
official Phase C method and results remain unchanged.

## Why 18/6 was a heuristic

The solver tries six candidates before choosing the parent for the
next term. Eighteen fits buy three rounds and leave six fits. This
protects every earlier numerical candidate, including the best of
those 18. It can still lose a good candidate from numerical round four.

The interpretation of those last six fits matters. We tested both.

* **Same parent.** Start the last round on the same numerical parent
  in all three arms. The first four offers in that round are identical.
  Only fits 23 and 24 can differ.
* **Separate branches.** Commit 18 numerical fits. Advance the guided
  search for six more distinct fits, reusing identical work when its
  turn comes. It can replace a term much earlier in the equation.
  This was the registered fixed 18/6 comparator.

In either case, L gives priority to Qwen's proposed drivers and memory
types. LF also allows Qwen to propose functions. The algorithm selects
arguments and placements, screens the edits, fits parameters and
chooses the final model. A guided search still considers ordinary
numerical edits. In a fresh simulated LF run, starting with guidance
used **7.24 explicit Qwen nominations per 24 fits**, on average.

## How to derive a policy

For each set of paid fits use the smallest error $e$ on an internal
reserve of training data, including the constant reference. The
objective is $U=1/(1+e)$. It is bounded so one difficult task cannot
dominate policy learning. Final forecasts are scored with uncapped NMSE.
This distinction matters when internal fit and forecast accuracy disagree.

For a history $h$ and $b$ remaining fits, the value function satisfies

\[
V_b(h)=\max_{a\in\{\mathrm{numerical},\mathrm{guided}\}}
\mathbb E[V_{b-1}(h,a,Y_a)\mid h,a],\qquad V_0(h)=U(h).
\]

The next fit has value both as a candidate and as a way to reach
later candidates. We estimated this value from earlier training traces
for 54 systems, with equal weight per system. These traces describe
fitted candidates on one part of training and their errors on another
part. The policy learning code uses only training scores.
The earlier forecasting results motivated the experiment. A task’s name, benchmark
family, hidden equation and future measurements are unavailable to the
allocator. With proposals held fixed, each search orders its own fits.
This lets us reconstruct the result of different allocations on those
earlier tasks without fitting a transition model.

The [method and proofs](PHASE_C_FIT_ALLOCATION_METHOD.md) give the
recursion and complexity. A finite dynamic program chooses among all
seven splits of each six-fit block and can ask one of four binary
questions before each later block. It is exact for this policy class
and empirical objective, up to rounding. A separate stopping rule can
switch after any individual fit. The optimum depends on the loss,
information available, allowed policies and population.

The learned LF rule opens with four shared and two guided fits.
Inspect the best reserve score reached by each search through its
own candidate sequence. A lead has to exceed the larger of 0.0001
and 5% of the smaller score.

| Guided lead after fit 6? | Next action | Second decision |
|---|---|---|
| Yes | Buy four numerical and two guided fits | At 12, finish with guidance if it still leads. Otherwise finish numerically. |
| No | Buy twelve guided fits | At 18, finish with guidance if it leads. Otherwise finish numerically. |

Relearning with each earlier system omitted in turn reproduced the
whole LF tree 50 times out of 54, and the opening move all 54 times.
The best fixed split under the internal objective was 4/20 in 53 of
54 omissions and in the full calibration. Under this constructor,
the first four offers coincide, so 4/20 reproduces guidance from the
start. Running that search directly requires fewer screening operations.

## Prospective forecasts

We committed the [design](PHASE_C_FIT_ALLOCATION_PLAN.md), the
[additional device study](PHASE_C_FIT_ALLOCATION_TRANSFER.md) and
[all forecasts](PHASE_C_FIT_ALLOCATION_LOCK.md) before scoring. The
192 simulations cover fresh parameters, inputs and observations within
three specified groups. Average over test records and both Qwen seeds,
then over systems. Normalize squared error by training variance. The
primary comparison is adaptive LF against separate-branch 18/6 LF.

| Procedure | Mean NMSE, 192 simulations | Median | Mean parameter trials | NMSE at equal trials |
|---|---:|---:|---:|---:|
| Numerical only | 0.071505 | 0.008943 | 554.6 | 0.071737 |
| L from the start | 0.071949 | 0.008929 | 552.6 | 0.071666 |
| LF from the start | **0.068424** | 0.008929 | 552.1 | **0.068118** |
| LF on a separate branch after 18 | 0.076354 | 0.011716 | 551.0 | 0.076628 |
| LF adapting only after 18 | 0.071911 | 0.008943 | 554.0 | 0.072061 |
| Adaptive LF | **0.068981** | 0.008929 | 551.9 | **0.068675** |
| LF by next projected gain | 0.071023 | 0.008943 | 554.5 | 0.071255 |
| LF completing both menus until they diverge | 0.075391 | 0.011473 | 551.3 | 0.076149 |

All primary methods pay for 24 fits with up to 24 parameter trials each.
The last column truncates the trial histories to a common count per output,
averaging 538.5 trials. This retrospective cap has no influence on earlier choices. A single
irreversible handoff learned at individual-fit resolution gave **0.068715**
at 24 fits. See the interactive report for the separate trial match for
this control.

Guidance from the start gave 24 lower, 138 tied and 30 higher NMSEs
relative to numerical search. The paired mean difference was −0.003081
with a 95% interval of [−0.008780, +0.001693]. A few large improvements
can lower the mean even if slightly more systems get worse than better.
Our recommendation reflects the value of exploring alternative
scientific hypotheses and the small estimated differences. These data
cannot establish predictive superiority or equivalence.

The additional sweep of all fixed schedules had its lowest observed
held-out mean at 5/19 (0.068324). This is a retrospective minimum.
We keep the rule learned on earlier systems. Its 4/20 split gave a
mean just 0.000100 higher.

### The originally intended common-parent comparison

| First 18 numerical fits, then six on that parent | Simulated mean | Matched trials | Changed final equation vs numerical |
|---|---:|---:|---:|
| Numerical | 0.071505 | 0.071507 | Reference |
| L | 0.073132 | 0.073129 | 67/384 |
| LF | 0.069772 | 0.069769 | 73/384 |

The [same-parent comparison](PHASE_C_FIT_ALLOCATION_PARENT.md) uses
its own common trial count. The paired mean change for LF against
numerical is −0.001733 with a 95% interval of [−0.006642, +0.002430].
The early hypotheses are valuable options, but the evidence for an
average advantage of adding them only at the end is inconclusive.

### Is it the feedback or the schedules?

| Adaptive LF minus comparator | Mean NMSE difference | Paired 95% interval | Lower / tie / higher |
|---|---:|---:|---:|
| Separate 18/6 | **−0.007373** | [−0.012701, −0.002586] | 64 / 107 / 21 |
| Numerical only | −0.002524 | [−0.008280, +0.002442] | 24 / 140 / 28 |
| LF from the start | +0.000557 | [−0.000416, +0.002087] | 2 / 187 / 3 |
| Same schedules randomly reassigned | +0.000012 | [−0.001072, +0.001507] | Expected loss over assignments |

The primary mean improvement is **9.66%** versus separate 18/6. The
paired interval uses 10,000 bootstrap samples of whole systems within
each group. The tie rule uses the same tolerance as above. A tie does
not prove equivalence. Further comparisons are descriptive.

The policy used the 4/20 path in 334 of 384 system–seed runs.
It chose different paths across the two seeds on 35 of 192 systems.
In 361 of 384 runs its entire selected model record matched the
original LF record. The [schedule exchange](PHASE_C_FIT_ALLOCATION_ROUTING.md)
kept the frequencies of the learned schedules and each system's own
proposals. Reassigning the schedules gave an expected **0.068970**.
Using the actual fitting results to assign them gave **0.068981**.
Most of the advantage over a late switch is explained by which schedules
were used overall. Feedback improved internal utility by 0.000397
over reassignment without a detectable forecast gain.

### Why a late switch can cost so much

This is an explanatory check after scoring. If two guided offers per
round differ from the numerical ones, six new fits can be entirely
consumed on the first three rounds. The two branches may also choose
different parents and share even fewer fits.

| Procedure | Runs with no fourth-round fit | Mean fits in round four | Four terms retained |
|---|---:|---:|---:|
| Separate 18/6 | 239/384 | 0.81 | 56/384 |
| Adaptive LF | 2/384 | 5.79 | 205/384 |
| Numerical only | 0/384 | 6.00 | 194/384 |
| LF from the start | 0/384 | 6.00 | 206/384 |
| LF on the same parent | 0/384 | 6.00 | 207/384 |

Count round four by an offer's position in **its own** search.
Counting payments 19–24 would obscure this difference. Terms exclude
the intercept. In the 239 runs without a fourth-round fit under 18/6,
the mean error went from 0.08575 to 0.07550 with adaptation.
That accounts for 0.00638 of the 0.00737 average gap. These runs are
a selected subset. The common-parent control provides separate evidence
on the value of keeping access to round four.

### Is the earlier numerical model still available?

A candidate is available if the method paid for the same terms with
the same nonlinear parameters. Check both the earlier 18-fit winner
and the eventual 24-fit numerical winner against each policy's set of
candidates before selection. These are counts over both seeds of 192
simulations. The numerical reference repeats identically across seeds.

| LF policy | Earlier winner available | Full numerical winner available | Different final equation from numerical |
|---|---:|---:|---:|
| Separate 18/6 | 384 | 222 | 188 |
| Adapt after 18 | 384 | 354 | 35 |
| Adaptive | 290 | 263 | 149 |
| Guided from the start | 283 | 257 | 154 |

The protected adaptive rule is an option if retaining the earlier
winner is a design requirement. It used all 24 numerical fits in 262
runs and three guided purchases in the other 122. It kept a prioritized
term in just seven final equations, compared with 65 for adaptive LF.

## What can a better allocator achieve?

With fixed proposals and self-contained, deterministic searches,
the best **available internal utility** under any interleaving is the
better of the two full-search utilities. The optimum varies by task
and is unknown in advance. For a given policy, the difference from
this ceiling can be computed after the fact by replaying both searches.

| LF allocation | Mean internal utility | Gap to ceiling | Systems missing the internal band on either seed |
|---|---:|---:|---:|
| Separate 18/6 | 0.958745 | 0.006363 | 98/192 |
| Numerical only | 0.962699 | 0.002409 | 41/192 |
| Adaptive | 0.964455 | 0.000652 | 20/192 |
| Guided from the start | 0.964583 | 0.000524 | 19/192 |
| Perfect information, for diagnosis | 0.965107 | 0 | 0/192 |

For example, **even perfect knowledge could add at most 0.000524**
to the starting hybrid's mean internal utility on these simulations.
That number applies only to this utility and these two frozen searches.
It says nothing by itself about future NMSE. The data argue for
improving the candidate searches before complicating their allocation.

The [prespecified one-sided bound](PHASE_C_FIT_ALLOCATION_METHOD.md)
for missing the internal band with adaptive LF is 16.62% at confidence
95%, assuming independence across simulated systems. It concerns
opportunities for selection during training. Neither the final gain
refit nor generalization has that guarantee.

## Where Qwen mattered

| Simulated group | Numerical | Adaptive L | Adaptive LF | LF from start |
|---|---:|---:|---:|---:|
| Main function available (64) | 0.001769 | 0.002256 | 0.002256 | 0.002256 |
| Main function outside initial library (64) | 0.093323 | 0.092468 | 0.082311 | 0.081971 |
| Earlier nonlinear simulator families (64) | 0.119423 | 0.122500 | 0.122378 | 0.121046 |

Adaptive LF beat adaptive L on six systems, tied on 186 and lost on
zero under the tolerance. Its mean change was −0.003427. Three systems
accounted for 96% of the net change. In the outside-library group the
same comparison gave five improvements, 59 ties and a mean difference
of −0.010157. These subgroup results are exploratory.

We can compare structure on the first two groups. They contain 128
simulators with two known paths, evaluated at two seeds each. Count a
path when the driver and type of memory both agree. Adaptive LF selected
both true paths in 173/256 runs and exactly those paths in 37/256.
The numerical counts were 174 and 38, respectively. Qwen nominated
the true main driver and memory in 49/256 runs. Among the 128 runs with
the main function outside the initial library, 21 nominated the correct
main path. No additional proposed function on the correct path passed
the numerical shape match to the main function. For functions in the
library, adaptive LF and the numerical search each selected the main
shape on its correct path and side of the memory in 106/128 runs.
The shape comparison allows scale and sign changes and uses a finite
set of points. It cannot establish symbolic equality.

**Example selected after scoring for the size of the gain.** On panel 4,
draw 31, seed 617, Qwen proposed a delayed response to the second input
and supplied $X^2\exp(-|X|)$. The fitted contribution was

\[
x=u_2/0.90955,\qquad
\dot z=0.34220(x^2 e^{-|x|}-z),\qquad
z(0)=0,\qquad \Delta\hat y=1.02331z .
\]

This is one term in a four-term model. Time is in sample intervals.
The fitted term is positive at a unit command and its magnitude scales by
$4/e\simeq1.47$ between unit and double commands. This passes the
formal prediction of less than doubling. The simulator actually
applies $1-e^{-|z|}$ **after** a damped oscillatory response. The
approximation improved NMSE from 0.69684 with L to 0.14319 with LF on
this seed. On seed 829 both gave 0.69684. There is no claim of exact
recovery or a repeatable improvement at every seed.

Across the 384 simulated LF adaptive runs, 65 selected models contained
an explicitly prioritized term. Thirteen retained a function outside
the ordinary library. For the 67 proposed hypotheses with a sponsored
term in a selected equation, the post-refit checks found 51 consistent,
8 contradicted, 7 mixed across terms and one unresolved. These are tests
of stated sign and scaling for a maintained command. A pass does not
establish the mechanism. The diagnostic affects attribution only.
In seven selections an individual term was certified to grow without
bound on a sustained unit command. A short forecast alone cannot rule
out that behavior.

**Examples chosen before scoring.** On panel 3, draw 30, seed 829,
adaptive LF retained a fourth term, a lag driven by the cube of a
difference. Its held-out NMSE was 0.03843 versus 0.05673 for separate
18/6. That fourth term came from numerical ranking. On panel 3, draw
38, seed 617, adaptive LF retained only a single lag. Its NMSE rose
to 0.42237 versus 0.20855 for 18/6 and 0.16847 for guidance throughout.
The [pre-scoring record](PHASE_C_FIT_ALLOCATION_LOCK.md) explains the
choice of these two examples using internal scores alone.

## Seven measured continuations

Each [DaISy record](PHASE_C_FIT_ALLOCATION_TRANSFER.md) contributes a
single chronological continuation of its last quarter. We supplied
recorded inputs and never updated the output from future observations.
These are conditional forecasts, with no assumption that changing
an observed input is a causal intervention.

| Record | Numerical | Separate 18/6 LF | Guided LF from start | Adaptive LF |
|---|---:|---:|---:|---:|
| Ball and beam | 9.331691 | 4.872294 | 4.872294 | 4.872294 |
| Flexible arm | 0.052115 | 0.080813 | 0.052115 | 0.052115 |
| Heat exchanger | 0.023068 | 0.023054 | 0.023275 | 0.023275 |
| Laboratory dryer | 0.021123 | 0.023677 | 0.016652 | 0.015612 |
| Lamp and plate | 0.022181 | 0.032868 | 0.045255 | 0.045255 |
| Layered wall | 0.053332 | 0.061244 | 0.054176 | 0.054176 |
| Wing flutter | 7.75e-7 | 7.75e-7 | 8.39e-7 | 8.39e-7 |
| **Mean** | **1.357644** | **0.727707** | **0.723395** | **0.723247** |

* The **ball-and-beam** result drives the apparent advantage over the
  numerical search. Adaptive LF gave 9.33169 on one seed and 0.41290
  on the other. The mean on the other six devices was 0.03174 for
  adaptive LF and 0.02864 for numerical search. We retain all seven.
  In this panel, using the same numerical parent until the last round
  gave 1.35682, essentially the numerical result.
* The **dryer** illustrates adaptation on the same data. The history
  of reserve scores led to a 20/4 allocation with seed 617 and a 4/20
  allocation with 829. Their NMSEs were 0.01690 and 0.01433. In
  comparison, separate 18/6 scored 0.02372 and 0.02363. Extending the
  same numerical parent also did well, scoring 0.01433 on both seeds.
* Treat the **wing** error with care. The output standard deviation
  fell from 1.154 during training to 0.000261 on the continuation.
  Repeating the training mean alone gives 5.13e-8 on this scale. The
  tiny NMSE provides weak evidence about dynamic accuracy.

On the **earlier** cascaded-tanks case that motivated 18/6, seed 617,
adaptive allocation and both protected variants recovered the numerical
0.68882 from the original hybrid's 3.45336. It is a useful regression
check. We keep those earlier systems out of the prospective estimates.

## Reproducibility and scope

* Qwen3.8-27B returned 398 state responses across both seeds. Two hit
  the token cap. Twenty-two responses, including both truncated ones,
  yielded no eligible state. All were kept. The remaining 376 received
  one function request each. The same responses are reused across
  schedules. The 774 calls cost 1,697,343 reported tokens and the nine
  ACES jobs used 2.07 aggregate H100 hours including startup.
* Inference and screening costs differ by method. Adaptive LF considered
  about 47,149 projected candidates per simulated run versus 35,870
  for guidance from the start. The offline replay of alternatives is
  research overhead. A deployed policy pays only for the fits it uses.
* A separate cold execution verified 3,184 allocation records including
  all paid decisions. After proposal generation the check removes the
  descriptions, normalizes the sample interval and reverses task order.
  The same training code runs for every record. One scalar output,
  the supported memory types and the restricted expression language
  remain assumptions. These data provide no direct evidence on general
  coupled nonlinear equation discovery.
* An independent matrix-exponential solver checked 2,053 model records
  covering 1,353,371 predicted values in the main comparison, with
  no fallback and maximum scaled response disagreement below
  $7\times10^{-11}$. The second solver shares the static function
  evaluator. All 94,979 exported per-record scores were also regrouped
  to verify the 2,985 main method–system rows and the reported means.

See the [replay instructions](PHASE_C_FIT_ALLOCATION_REPLAY.md) for
the complete procedure and how to generate the interactive report. The primary forecasts,
the [schedule exchange](PHASE_C_FIT_ALLOCATION_ROUTING.md) and the
[same-parent control](PHASE_C_FIT_ALLOCATION_PARENT.md) are bound
to the [pre-scoring commitment](PHASE_C_FIT_ALLOCATION_LOCK.md).

### Verification after scoring

A fresh copy contained the training and future input records, design
receipts, calibration and the original Qwen journals. It contained no
outcome vault, scoring files, fitted models or precomputed forecasts.
Replaying all three panels reproduced the exact three identities
committed before scoring at `4acf1743`. These results can be checked
against the following identifiers in the local output folder.

| Record | File | SHA-256 |
|---|---|---|
| All outcomes | `outcomes.json` | `669b357f98f7c48ec1812a9f92b8bc4d38363e7b492a62f2529ef319b9536c81` |
| Main comparison | `fresh-summary.json` | `82b8af710476d0a0d89b846ce667ebf38ac266b1b377c621181b41d2c74b4a5a` |
| Fit-by-fit control | `fresh-switch.json` | `b5d0f0d7992dae91fd9ad5c3e573c8acf96003f0ee6a24f4bd9fcce62f169089` |
| Schedule reassignment | `exchange.json` | `4d6e6b8fa9728895e038c5eb1b7dd25203daa25fef67a8db00a61b6bf66ac468` |
| Same-parent comparison | `final-round-scores.json` | `42720927b65aca42ea75f18eda97d105d3570cfe971ce39a5a0f0b735c346165` |
| Independent rollout check | `verification.json` | `baefdfb0ab9f97b681a84014d611474a33b10980c653a7eb4b56001ee743ce8f` |

The official pipeline, its benchmarks and the mathematical search
families were unchanged. These comparisons cover allocation between two
existing searches. An adaptive choice of **how many nominations within
a round** would require a different experiment because it changes
which parent is expanded and which candidates become available later.
