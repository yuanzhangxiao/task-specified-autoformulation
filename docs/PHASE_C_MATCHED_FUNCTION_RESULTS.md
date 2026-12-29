# When to request another function

29 December 2026 · [Registration](PHASE_C_MATCHED_FUNCTION_PLAN.md) ·
[Replay guide](PHASE_C_MATCHED_FUNCTION_METHOD.md) ·
[Function policy](PHASE_C_FUNCTION_REVISION.md)

**Keep the ordinary invitation rule for now.** A useful function can be
missing even after a serious coefficient refit and a deterministic library
search. The clearest successes came when the graph already contained the
right variables. On independently prepared systems, asking more often
produced no material forecast improvement over a library with the same
additional opportunities. The data also identify a different obstacle.
Three constructed graphs omitted an input whose effect was visible in
the training data.

## Which language calls did we test?

The hosted pipeline has three distinct interfaces.

| Stage | What the model supplies | Who decides what is fitted |
| --- | --- | --- |
| Initialization | Four graph proposals from the public description | The constructor merges them with deterministic proposals |
| Optional `--llm-feedback` | A replacement graph using the fitted equations, failed scientific checks and training discrepancies | The editor can allocate a pair of existing revision starts to a legal new graph |
| Optional `--function-expansion` | Up to three analytic operations in a restricted grammar, using a single abstract argument `T` | The runtime picks the derivative, participating signals, argument and settings, then jointly fits the new amplitude and the prior coefficients |

In the earlier scripted demonstration both options were enabled. The
deliberately problematic prompt required a load effect. The first fit
lacked it. The simulated responder proposed a graph with both inputs and
damped feedback. Its two starts competed with deterministic revisions.
The selected graph was the deterministic edit adding the load to the
position rate. The later scripted function suggestion `T*exp(-T**2)`
won its own comparison. That demonstration checks message passing and
selection. It gives no estimate of a live model's discovery ability.

For this experiment **LLM graph revision was off throughout**. The
matched function comparison reused a specific parent per system across
all models. The separate whole-pipeline run collected actual initial
language proposals and used deterministic graph revisions. Results from
these two experiments answer different questions.

## Four policies from each shared parent

The ordinary gate checks a bounded refit, repeated evidence of remaining
error at a specific rate across distinct training designs, and whether a
flexible probe still has an advantage after deterministic function search.
It can recheck at an improved incumbent. Each direction is assessed using
first-order responses on omitted training designs. These are local
diagnostics, without a claim of global convergence or of exhaustive search.

We compared standard invitations against the ordinary library, and broader
invitations against a broader library. The latter pair could reopen a
completed library screen or revisit a rate that narrowly or substantially
missed the initial repeatability test but had some positive evidence.
Both kept the downstream screening, numerical and scientific checks. A
reopened location can receive a library trial even if no language
suggestion survives. No relaxation forced a call for unresolved
optimization, an adequate baseline, or an unsupported model form.

Each arm could spend one coefficient refit, three ordinary starts and
three final starts with a cap of 108 evaluations per start. A proposed
operation could displace an eligible library alternative. A winner can
beat the common prefix yet lose to the displaced alternative. We used
identical request evidence and settings across models, with three
repetitions. A standard invitation used the very same answer under the
broader policy. Each phase was sealed and replayed, with decisions locked
before opening the schedule-only prediction phase.

We score post-initial squared errors divided by fitting variance including
starts, equally weighting targets, schedules, repetitions within system,
and systems. A material change must exceed **both 0.0001 NMSE and 5% of
the comparator**. Lower is better.

### Mean scores using GPT-OSS-120B

| Panel | Systems invited, standard / broad | Parent | Library | Standard | Broad library | Broad invitation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh synthetic transfer, 8 | 0 / 4 | 0.06159190 | 0.05772314 | 0.05772314 | 0.05772314 | 0.05772348 |
| Known graph, 12 | 6 / 11 | 0.39647870 | 0.00767702 | 0.00566926 | 0.00767278 | 0.00566390 |
| Earlier construction, 8 | 0 / 4 | 0.31477753 | 0.24985001 | 0.24985001 | 0.20902263 | 0.20648485 |
| Public benchmarks, 9, **training only** | 1 / 4 | 0.01126563 | 0.00969676 | 0.00968494 | 0.00969676 | 0.00968356 |

### Model sensitivity at the same sites

| System panel | Standard Gemma 4 | Broad Gemma 4 | Standard Qwen4 | Broad Qwen4 |
| --- | ---: | ---: | ---: | ---: |
| Fresh transfer | 0.05772314 | 0.05772314 | 0.05772314 | 0.05772697 |
| Known graph | 0.00678490 | 0.00678057 | 0.00618634 | 0.00618197 |
| Earlier construction | 0.24985001 | 0.20860178 | 0.24985001 | 0.20891799 |
| Public, training only | 0.00969512 | 0.00969512 | 0.00969095 | 0.00969095 |

**Fresh transfer was primary.** Astra, a separate AI agent, designed eight
systems and withheld their four response curves each until all forecasts
were sealed. Our independent scoring implementations agreed within
2.8e-17 absolute error across the 672 forecast scores and corresponding
contrast and comparison checks. All 672 forecasts passed numerical checks.
One system lacked full formal support across all arms. No standard
invitation fired. Of the 36 extra calls across the four reopened systems,
five produced a fitted proposal and two produced a selected proposal,
both on the same system. Both very slightly worsened overall error while
improving the drive contrast. Two further systems stopped with unresolved
optimization and two were already accurate. The result leaves those
optimization stops untested.

**Known graph was a capability check.** Each of twelve related forcing
laws had six training events and three reserved commands. All 756
forecasts passed. Standard GPT-OSS lowered mean NMSE by 26.2% versus the
library, with three material system gains and one loss. On law 7 its score
rose from 0.000134 to 0.000469. Gemma and Qwen had 2/0 and 3/0 material
gains/losses respectively. In repetition 2 GPT-OSS recovered
`T*exp(-T**2)` with the runtime choosing `T = 3*tanh(drive)`, giving
forecast NMSE of 1.81e-11 and 6.49e-11 on laws 5 and 6.

There is substantial **concentration risk**. In a post hoc check those two
laws, which share the same shape with different signed amplitudes,
contributed 98.5% of the net GPT-OSS standard gain. Its median error
increased from 0.0001084 to 0.0002757. Excluding those two, the mean was
0.0057603 for the library and 0.0057252 with GPT-OSS. The pair accounted
for 99.5% of Gemma's net gain and 98.0% of Qwen's.

**Earlier construction** held the original scripted sketches fixed. The
broader library improved two systems, before counting the reply itself.
It explains 94.1% of the reduction from ordinary library to broad GPT-OSS.
One schedule in 24 failed the independent mesh check for every arm, so
21 of 504 scheduled forecasts used persistence. Including them gives the
table above. On common valid support the ordinary library, broader
library and broader GPT-OSS means were 0.2149381, 0.1741108 and 0.1715730.

**Public training** used the earlier deterministic parents. The standard
invitation came on one system. The small changes there are training gains
only. The formal support flag stayed unchanged across all 21 choices in
each of the 37 systems. A structurally supported equation can still miss
an optional effect or misrepresent the physical mechanism.

## Was the rule too conservative?

The standard rule covered seven of 37 systems, generating 63 function
requests across models and repetitions. The broader rule added 16 systems,
ten after a library screen and six by revisiting a location. Of 144
extra requests, 117 were on 13 synthetic systems with forecast scores and
27 on three public systems scored only in training.

Two of the 117 exceeded the improvement threshold against the broader
library, with no material loss. Both came on earlier construction controls
and used seven starts on each side.

| System | Reply | Broader library | With reply | Objective calls, library / reply |
| --- | --- | ---: | ---: | ---: |
| 4 | Gemma, repetition 0, `tanh(T**2)` | 0.053360 | 0.050375 | 140 / 181 |
| 7 | GPT-OSS, repetition 2, `log1p(exp(T))-log(2)` | 0.691622 | 0.653230 | 183 / 150 |

These two cases illustrate the division of work. For system 4 the runtime
chose `T = 1.25*X - 5*Y`. For system 7 it chose
`T = -0.75*X - 0.75*Y + 0.375*X*Y`. The LLM supplied only the outer
function. The runtime chose both the drivers and the additive or
multiplicative interaction using training evidence.

After averaging the three repetitions within each system and model,
**zero of 39** comparisons showed a material change. The largest absolute
gain was 0.02130 on earlier system 7, or 3.08% of its comparator.
The threshold matters. Using only the direction outside a 1e-12
numerical tolerance gives 11 improvements, four regressions and 24 ties.
Neither the 117 draws nor the 39 means represent independent systems.
These findings concern spending an invitation with the current screens,
grammar and budget. They do not estimate the chance that an unrestricted
proposer or a different optimizer could improve every skipped system.

### What did the conservative rule pass over?

This count follows only synthetic requests with actual reserved forecasts.
One reply can contain three expressions. For each column we count a reply
once if at least one expression reached that stage. The last column
applies the same materiality rule after averaging repetitions within
each system and model.

| Reason for call | Systems | Replies | Usable | Fit | Chosen | Material forecast gains / losses | Gains / losses after averaging |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 6 | 54 | 41 | 41 | 23 | 17 / 4 | 8 / 1 of 18 |
| Reopened after library | 8 | 72 | 46 | 46 | 18 | 1 / 0 | 0 / 0 of 24 |
| Revisited earlier rate | 5 | 45 | 37 | 14 | 10 | 1 / 0 | 0 / 0 of 15 |

The two extra groups together yielded 83 usable replies and 28 selected
functions. Only two changed forecasts materially. The rule missed some
individual successes. A blanket expansion also spent many invitations
on fitted terms with little effect. All six ordinary calls at the
system level were on known graphs, so differences in these rates are
confounded with the quality of the starting graph. They do not by
themselves show that the gate ranks comparable systems correctly.

## What did the models supply?

We authenticated all 207 matched requests at the 23 sites. Each model
received 69 requests with three expression positions per reply. All 207
finished normally. Ten explicit rate-limit refusals required retries.
There were 168 distinct response texts. Counts below include requests
with no usable expression. The two rightmost columns compare **training**
loss with that request's deterministic alternative.

| Proposer | Usable expressions / 207 | Distinct strings | Replies with ≥1 usable / 69 | Reached fit | Selected | Material gain | Material loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS-120B | 151 | 64 | 66 | 54 | 29 | 8 | 3 |
| Gemma-4-31B-it | 45 | 18 | 25 | 20 | 11 | 5 | 0 |
| Qwen4-35B-A3B | 174 | 128 | 60 | 48 | 18 | 6 | 1 |

The selected count is per request, including selections that improved
the common prefix by too little to beat the competing library materially.
Before selection, GPT-OSS, Gemma and Qwen supplied 85, 29 and 87
operation instances that received at least one full fit. These consumed
160, 56 and 139 proposed starts. Respectively 159, 56 and 139 qualified
numerically, and 49, 20 and 33 passed admission. One instance can lead
to several starts with different arguments. Qwen supplied the widest
syntactic variety. GPT-OSS had the most selected replies. Neither count
alone establishes superior predictive performance.

### What changed in the cost?

These are logical totals on the invited system and repetition combinations.
Each count includes the refit and the ordinary library search. Physical
checkpoints were shared for identical work. CPU and language
generation budgets are separate from this table.

| Requests per proposer | Comparator | GPT-OSS | Gemma | Qwen |
| --- | ---: | ---: | ---: | ---: |
| 21 ordinary, starts | 147 | 147 | 147 | 147 |
| 21 ordinary, objective calls | 2,040 | 2,583 | 2,102 | 2,030 |
| 48 additional, starts | 255 | 262 | 261 | 259 |
| 48 additional, objective calls | 4,545 | 5,053 | 4,710 | 4,628 |

The ceilings matched. Actual optimization costs varied because the
number of usable directions and convergence varied. The invitation
experiment also paid for one service call per location and repetition.

### How much was function quality?

Two additional checks were made after scoring. Neither affected the
selection procedure.

* **Equivalent expressions.** At least three of 58 selected expressions
  already have a deterministic representation after centering, signed
  gain and argument choice. The learned term with `tanh(0.5*T)` uses
  coefficients that halve to an available setting. The coefficient
  multiplying `-0.5*asinh(T)` can absorb the factor. And
  `softplus(T)-softplus(-T)` is exactly `T`. That last reply coincided
  with a public training NMSE change from 0.0005011 to 0.0002361. It
  installed a different argument and refit. A new function family was
  unnecessary to express it. The duplicate screen used finite grids
  followed by checking these identities. It might miss other equivalents.
* **Known forcing.** On the eleven non-affine controls compare the known
  rate shape with the closest expression from each reply under the
  existing one-coordinate argument grid, supplying the correct driver.
  Center each function at zero, remove the free linear drive component,
  and measure the squared sine of the angle between the remaining vectors.
  This accommodates signed gains. Use 257 equally spaced drive levels
  in [−1,1] and check on 256 staggered levels. Two laws already have exact
  library matches. On the remaining nine, 3/27 GPT-OSS, 3/27 Gemma and
  5/27 Qwen replies reduced this discrepancy by at least half relative
  to the best built-in shape. All eleven were on three ordinarily invited
  laws and all eleven yielded material forecast gains. Only the two
  GPT-OSS matches on the related peaked laws recovered an exact new shape.
  This favorable single-driver calculation uses the generating equation
  of these artificial controls. It cannot be used for model selection.

## A limitation that an invitation cannot fix

On fresh systems s02, s04 and s07 the graph omitted the optional load
input. Even a perfect choice of a nonlinear operation on existing
ancestors cannot represent its effect. In particular GPT-OSS suggested
`atan(T)` on s02, but the actual argument needed both drive and load.
The runtime could supply only drive at that site. Across these three
systems 23/27 broader replies passed parsing and none passed the later
screens to a full proposed fit. Every retained graph generated exactly
the same predictions within the reserved pairs differing in load.

For a deterministic, uniquely solved graph with common hidden preparation,
group events with exactly the same time grid, measured starts and histories
of every supplied variable that can reach the target. A graph of that
form predicts one common curve per group. At each knot the best unrestricted
common prediction is the group mean. For two events this costs one quarter
of the squared observed difference, averaged over the pair. In general,
sum the within-group population variance over post-start samples, average
within each event, weight each group by its event count, divide by the
training variance, and average over targets. This lower bound is independent
of the coefficients. A positive bound rules out exact interpolation
conditional on these assumptions. It does not quantify an achievable gain
or identify which of several paths should be added.

| Fresh case | Fitted parent NMSE | Training floor | Reserved floor after lock |
| --- | ---: | ---: | ---: |
| s02 | 0.1205884 | 0.0685414 | 0.0258424 |
| s04 | 0.0308175 | 0.0129857 | 0.0060798 |
| s07 | 0.0146437 | 0.0063839 | 0.0125202 |

Each had three disjoint training pairs and two singletons. Astra
independently verified the floors on the training inputs. These were
the only positive training floors among the 36 differential parents.
The remaining public algebraic readout is outside this diagnostic.
This check considers even dormant structural paths available and makes
no inference from a zero floor.

The post-study [input diagnostic](../scripts/function_comparison/omission.py)
is separate from the frozen decision path. Given an ordinary discovery
result with its pinned public training packet, run

~~~bash
python -m scripts.function_comparison.omission "$packet" "$run" "$result_pin"
~~~

It checks dense, clean observation and common preparation, and declines
inconsistent clean repeats. It reports both an aggregated bound without
double-counting and individual-input comparisons for attribution. A
positive joint bound alone does not identify the missing driver if
several drivers always vary together. The calculation uses exact rational
within-group arithmetic on the stored floats, with the recorded fitting
scale, and rounds the final bound down. It assumes genuine data differences
rather than noise, uncontrolled initial conditions, label-dependent
predictions or variable numerical fallbacks.

The practical next comparison is to give **deterministic graph revision**
a chance to repair a measured missing dependency before asking for a
different function of the existing variables. An optional signal allowed
by the public description must remain optional in the scientific reading.
An error floor supplies a reason to examine a graph edit. It is not a
license to override an exclusion.

## Initial proposals in end-to-end public runs

We ran discovery from the public inputs for all 81 combinations of nine
systems, three language models and three repetitions. All fits used all
16 training events. Four proposals per fit gave 108 requests per model.
These runs always included the ordinary deterministic constructor and
could make deterministic graph revisions.

| Initial proposer | Parsed | Truncated | Other invalid | Same final fit as earlier deterministic run / 27 | Selected unedited + edited sketch slots / 27 | Training NMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS-120B | 45 | 59 | 4 | 23 | 0 + 2 | 0.01166120 |
| Gemma-4-31B-it | 102 | 1 | 5 | 16 | 3 + 5 | 0.01255536 |
| Qwen4-35B-A3B | 106 | 0 | 2 | 20 | 1 + 2 | 0.01437347 |

The earlier deterministic training mean was 0.01126563. A proposal can
displace another candidate and influence the selected model even if
the sketch itself loses. The two counts refer to the selected slot
in the initial pool, either a raw sketch or a deterministic variation
on one. A winner from the subsequent deterministic graph revision
has its own slot and is outside those two counts, whatever its parent.
Only four selected graphs exactly matched the raw proposals. Slot
counts alone cannot isolate the effect of the language model.
The limited formal support flag was true for six of 27 selected forecasts
with each provider. All 27 forecasts were retained in the denominator.
This flag does not certify a unique physical interpretation.

The common 1,760 output-token cap was particularly restrictive at the
first stage. Six GPT-OSS fits had no parsed sketch. Four of those had
all four requests truncated. The service reported 146,684 reasoning
tokens among 174,264 GPT-OSS completion tokens on this stage. The
models differ in how they use the allowance. Every
function reply finished normally under the same cap. This suggests
checking the cost and utility of larger initial budgets separately.

### Resource accounting

Each column sums the 27 fits for that model except the maximum.
The optimizer column includes initial construction and deterministic
graph revision. The controlled function follow-up is separate.

| Proposer | Initial starts | Revision starts | Optimizer evaluations | CPU seconds | Maximum CPU seconds per fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS | 1,080 | 240 | 96,817 | 12,538.95 | 1,194.37 |
| Gemma | 1,080 | 180 | 93,439 | 10,111.93 | 780.24 |
| Qwen | 1,080 | 240 | 95,728 | 11,193.70 | 858.44 |

All 81 met the 1,500 CPU-second common budget, with a median of 372.99
seconds and no interrupted fit. We included local process CPU through
selection and export, remote client CPU and portable packaging. This
excludes service GPU time, waiting on responses, job orchestration and
subsequent verification. The common and published budgets therefore
have the same selected forecast for each new run. These two rows are
the same evidence.

The static comparison uses the locked results **before** the optional
function stage. The primary prospective entry is GPT-OSS under the
common cap with all three repetitions. No development evaluation or
final draw was run. The earlier unmetered deterministic and hybrid
archives are historical comparators.

### Additional function calls after graph fitting

Only 15 of 81 graph fits passed the ordinary invitation rule, on two
of the nine tasks. A library-only continuation and the proposed
continuation each start from that run's fitted graph. No broadening
was tested here. Absolute differences between models reflect changes
in the starting graph as well as the proposed functions.

| Proposer | Called | Usable reply | Reached a fit | Chosen | Graph alone | Library extension | With invitations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS | 4 | 3 | 2 | 1 | 0.01166120 | 0.01024773 | 0.01024608 |
| Gemma | 6 | 1 | 1 | 1 | 0.01255536 | 0.01137215 | 0.01137050 |
| Qwen | 5 | 4 | 3 | 1 | 0.01437347 | 0.01157814 | 0.01156752 |

The last three columns are training NMSE across all 27 runs per
provider. Of 66 skips, 44 already had adequate error, nine used an
unsupported algebraic readout, nine lacked shared rate evidence and
four lacked a repeated advantage. The library continuation consumed
88 starts and 1,613 calls, and the language version used 89 starts
and 1,653 calls. Actual work can vary under the common ceiling.

All three selections occurred on the same system. GPT-OSS and Gemma
each supplied `atan(T)` once with a winning argument
`T = 0.75*Y + 0.375*Y**2`. Training NMSE fell from 0.0005011 to
0.0004566. In Qwen repetition 1 the model supplied
`atan(T)-0.5*T/(1+T**2)`. The runtime chose
`T = 0.75*Y + 0.1875*Y**2` and fitted the equation jointly. Both
arms used seven starts. Error fell from 0.0005011 to 0.0002144,
a material gain in that run. Here `Y` is the bounded second
coordinate of the site. After averaging all three repetitions on
the system, none of the three models produced a material change
relative to its own library. Formal support never changed. None of
these comparisons used future benchmark outcomes.

### Why cache the actual answer?

In a post hoc overlap check, eight of the 15 additional request bodies
were identical to earlier public requests in the fixed-parent study,
including model, temperature and seed. Each was part of a separately
registered study unit and had a different service response ID. All
eight came from the same system. We checked the equation, optional
term and fitted coefficients directly, since provenance differs.
The eight graph parents and eight library fits matched exactly.

Seven pairs had different reply text and different sets of usable
expressions. Five pairs ended with different fitted equations or
coefficients. One training difference in each direction was material.
This incidental repeat is small and dependent. It shows that repeating
the same request can change the result. We use the recorded responses
for replay and never pick the better of two runs.

## Scope of verification

* The live numerical path used `7da3955a` for the underlying discovery
  and function policy, with comparison code added after the
  registration at `8cf93ea6`. All four policies per case were fixed before
  synthetic forecasts were scored. The unit of the comparison is a
  system with its registered repetitions.
* Across the three phases the service returned 546 answers from 583
  attempts. All 37 extra attempts were explicit rate-limit refusals.
  Reported service usage totaled 1,365,468 tokens. No failed or
  truncated answer received another draw.
* The forecast entry at `385fcfbee2642a23f4fe8b8d00b3c6df20a6392f`
  needs only the compact fitted model, roster and public handout.
  Replaying all 20 labels for nine systems and 16 **training** events
  each reproduced all 2,880 mock submissions, including 288 historical
  ones. Both budget labels for each new fit are counted here. The
  v2.5 reader accepted them all. The independent integration check
  found no fallback and a maximum discrepancy of 0.0001144 training
  SD. This tests compatibility at the observed samples.
* Synthetic reference responses, raw service receipts, fitting ledgers
  and private exports stay outside Git. The local report includes
  system and repetition details, accepted formulas and the issued
  trajectories. The [method](PHASE_C_MATCHED_FUNCTION_METHOD.md)
  describes the reproducible command interface.
