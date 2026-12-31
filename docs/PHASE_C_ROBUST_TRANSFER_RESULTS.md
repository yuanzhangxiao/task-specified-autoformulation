# Which changes helped on 48 unfamiliar systems?

31 December 2026 · sealed synthetic transfer experiment · `robust-transfer-1`

[Registered design](PHASE_C_ROBUST_TRANSFER_PLAN.md) · [Reproduction](PHASE_C_ROBUST_TRANSFER_REPLAY.md) · [Earlier panels](PHASE_C_ROBUST_TRANSFER_RETROSPECTIVE.md) · [Final pathway check](PHASE_C_ROBUST_TRANSFER_PATHWAYS.md) · [All comparisons and costs](PHASE_C_ROBUST_TRANSFER_ACCOUNTING.md)

**The clearest gain came from handling an invalid forecast.** The same
trained equations, with alternatives selected entirely on training data,
reduced mean NMSE from 0.82321 to 0.46424. All 528 valid forecasts were
identical. All 48 replacements improved over holding the initial
measurement constant. They still count as substitutions with no credit
for the primary scientific hypothesis.

**Simplification reliably reduced the size of this collection of
equations. Its predictive benefit was concentrated in two systems.**
At the same number of nonlinear starts, allowing deletions lowered
mean NMSE by 4.00%. Thirteen systems improved, twenty tied, and fifteen
got worse. Only two changed materially. One of those two kept its
original equation. The evidence supports searching smaller graphs
while protecting existing responses. It is weak evidence for predicting
which individual forecasts will improve.

## Results on the fresh panel

Astra and Orion are collaborating AI agents. Astra independently
prepared the systems and reference solver, held the input schedules
until the training lock, and generated the answers only after checking
the sole forecast submission. Orion fitted the models from public
training packets, submitted the forecasts and reproduced the scores.
There was no official benchmark validation or test access.

| Policy | Main difference | Mean NMSE | Median | Worst system | Constant forecasts |
| --- | --- | ---: | ---: | ---: | ---: |
| Routed | Pre-existing search with LLM function proposals | 0.823208 | 0.065002 | 8.1713 | 48 |
| Backup | Try earlier qualified equations | 0.678932 | 0.059088 | 6.0771 | 22 |
| Invariant | Try a stable learned filter | 0.488684 | 0.059088 | 2.8521 | 0 |
| Shield | Try both in a training-fixed order | **0.464238** | 0.059088 | 2.8521 | 0 |
| Polish | Three further fits of the same graph | 0.807079 | 0.065002 | 8.1715 | 48 |
| Direct | Reserve a direct input term when justified | 0.807054 | 0.065002 | 8.1715 | 48 |
| Compact | Use up to two of the three slots on smaller graphs | 0.774758 | 0.059088 | 8.1713 | 48 |
| Combined | Compact primary with the shield backup rule | **0.415789** | **0.050163** | 2.8524 | 0 |

Each row includes all four future interventions per system and all
three repetitions. First average the post-start squared errors divided
by the target's population variance on the complete training records
including starts. Give equal weight to targets, interventions,
repetitions and systems. Median and worst refer to the 48 system means.
The 576 issued forecasts per row contain only 192 distinct requests.
A material change must exceed both 0.0001 NMSE and 5% of the comparison
score. There are 24 paired families. The ranges show the middle 95%
of 20,000 paired resamples of whole families, a sensitivity analysis.

| Matched question | Lower / tied / higher error | Material gains / harms | Relative change | Family range |
| --- | ---: | ---: | ---: | ---: |
| Shield vs routed, identical primaries | 10 / 38 / 0 | 10 / 0 | −43.61% | [−68.13%, −12.58%] |
| Compact vs direct, three starts each | 13 / 20 / 15 | 2 / 0 | −4.00% | [−11.39%, −0.0052%] |
| Combined vs routed, complete policies | 19 / 20 / 9 | 11 / 0 | −49.49% | [−71.78%, −20.22%] |

These are estimates on one designed panel. The median paired change
was zero in all three comparisons. Combined's largest increase in a
system mean was 0.001604. Nine systems did get worse, even though
none crossed the materiality threshold. Compared with routed,
combined also reduced the normalized error of the paired input
responses from 1.1555 to 0.6836 for the first input and from 0.8989
to 0.5079 for the second. Formal support was unchanged on every
request in that comparison, at 455 of 576. Supported means that the
selected primary met the encoded public requirements. It does not
identify a physical mechanism or guarantee accuracy.

## Why a check can exist and a path still be missing

A public requirement and a matched intervention answer different
questions. The graph checker enforces declared dependencies, then
checks activity after fitting. An optional driver can still have a
large measured effect. The deterministic history check separately
asks whether any function using just the available arguments could
distinguish two events. The key is equality of accessible histories
through the comparison time under common preparation, shared
coefficients and equal starts. Equality of the latest input sample
alone is insufficient.

The earlier constructor did not use this history check to edit every
nominee. On the five difficult systems that motivated the study, it
would have found a discrepancy in 14 of 15 library fits. Only eight
would have breached the older 0.10 aggregate limit. The subsequent
routed search tried graph repair on all fourteen. In one example,
two observations differed by 0.519 even though the bound on overall
NMSE was only 0.01497. No new function of the old arguments can
separate that pair. The [earlier audit](PHASE_C_ROBUST_TRANSFER_RETROSPECTIVE.md)
and [nomination check](PHASE_C_ROBUST_TRANSFER_INTAKE_RESULTS.md)
explain the covered stages and denominators.

The new continuation checks the actual routed winner before spending
another nonlinear slot, including winners with a fitted function.
It screens each proposed structure before fitting. A missing driver
with an isolated training bound above both 0.0001 and 5% of current
loss warrants a direct connection attempt. A deletion that raises any
target's history floor beyond numerical tolerance is rejected. The
original upstream queues remain unchanged.

All ten material conflicts on the fresh routed models got that attempt.
One new connection passed. For each of three systems, all three
repetitions still had a material conflict. All nine passed their stated formal
requirements. They represented **24.1% of combined loss** and every
one of their 36 forecasts was a valid primary. Two systems gained too
little from a plain additive link. The third failed a numerical check
during fitting. [The separate training report](PHASE_C_ROBUST_TRANSFER_PATHWAYS.md)
shows both findings, named training examples and the limits of this
inference. No performance-based switch chooses the backup.

## Forecast failures

**Persistence** predicts the measured initial value of every output
for the entire event, at every sample. For example, two measured starts
of 2 and 5 give constant curves at 2 and 5. No part of the rejected
trajectory is returned. Every such error stays in the score.

The [earlier second panel](PHASE_C_ROBUST_TRANSFER_RETROSPECTIVE.md#the-twelve-failures)
had twelve such forecasts, four distinct schedules repeated three
times. Those twelve contributed 58.59% of loss. Replaying the new
backup order reduced mean NMSE there from 0.074304 to 0.035582. On
the earlier first panel there were no failures and no change from
backup. Combined was slightly worse there, by 0.64% in mean NMSE.
These are separate retrospective checks.

On the **fresh** panel, routed had 48 failures across 16 schedules on
ten systems, accounting for 55.97% of its loss. The shield order served
26 earlier fitted equations and 22 numerical filter forecasts instead.
Error on those 48 forecasts fell by 77.92%. Using the filter alone
helped 45 but hurt three relative to persistence. The ordered policy
beat the filter alone on average but was worse on two systems.
The filter is selected by omission of whole training designs and
starts at the exact supplied state. For nonnegative outputs it evolves
a square-root coordinate and squares the answer. A different equation
or filter is recorded for the entire event, with no scientific credit.
Persistence remains the last available route.

Astra independently replayed all rejections. Collapsing identical
fits within each schedule left 27 numerical problems.

* **39 records, 24 distinct problems.** A constrained state genuinely
  became negative. DOP853 and Radau agreed. Independent interval
  enclosures placed at least one constrained state strictly below
  zero at a recorded time for every distinct problem. Greater
  precision cannot fix these equations at their fitted coefficients.
* **Nine records, three distinct problems.** The original RK4 checks
  with four and eight substeps per forcing interval disagreed. With
  eight and sixteen, all passed the same tolerances. For the one with
  a constrained target, the interval check certified a positive value
  throughout. This is evidence for a bounded numerical retry. No
  predictions or scores were replaced using this later analysis.

A separate [sufficient boundary condition](PHASE_C_ROBUST_TRANSFER_DIAGNOSTICS.md)
certified six of the 93 routed fits with constrained states. All 24 of
their forecasts passed. The other 87 fits were inconclusive, with 42
failures in 348 forecasts. The remaining 51 fits had no constrained
states and six mesh failures in 204 forecasts. The proof is conservative.
An inconclusive sign check is a poor reason to discard an entire graph.

## What the simpler search bought

The two methods share the first optimization. Direct can restart
twice. Compact can instead delete an entire process or a hidden state
and every incident process, then jointly refit. It retains the old
solution as an option. It favors fewer states, then fewer processes,
then fewer parameters within the larger of 0.000001 and 1% of the best
admitted training loss. New links, retained functions and previously
matched responses undergo additional checks.

| Across 144 primary fits | Routed | Direct | Compact |
| --- | ---: | ---: | ---: |
| Hidden states | 216 | 216 | 200 |
| Processes including added functions | 1,327 | 1,328 | 1,228 |
| Parameters including free starts | 1,713 | 1,714 | 1,589 |
| Mean training NMSE | 0.068376 | 0.067890 | 0.067710 |

Compared with routed, 71 fits across 26 systems shrank, 72 retained
the same size and one added a missing dependency. Of the 71 reductions,
55 removed a process and 16 removed a hidden state. Four lost their
last hidden state. On 40 of these 71 fits the training loss was
slightly higher than direct, on 25 it tied within 1e−10, and on six
it was lower.

Two systems accounted for about 98% of the mean improvement from
direct to compact.

* **s16.** Deleting a constant term and refitting took training NMSE
  from 0.012407 to 0.0000716 and forecast NMSE from 0.92731 to 0.01558.
  All seven surviving parameters changed. Setting the constant to
  zero and transferring these values into the larger graph reproduced
  the smaller solution exactly. This is evidence of a better numerical
  solution within the larger family.
* **s42.** Compact kept the incumbent unchanged. Direct picked a new
  fit with training loss 0.016511 instead of 0.016558. The schedule
  that failed the mesh check changed from slot 2 to slot 3. This put
  persistence on a more costly event. Mean forecast error was 1.31018
  for direct and 0.70468 for compact. Neither method simplified this
  equation.

In a [post-scoring check](PHASE_C_ROBUST_TRANSFER_EMBEDDING.md) we
disabled only the deleted processes in the larger graph and copied
the surviving parameters. All 71 transplanted points reproduced every
retained training state on both meshes and the training loss exactly.
All 55 process deletions passed numerical and activity checks in
the larger graph. The 16 hidden-state deletions left an inactive
state there. The extra state would have failed the activity check.
The smaller graph can thus be easier to fit or more faithful to the
active dynamics even when the larger equation can express its curves.
This check cannot establish that a term was physically absent.

## Decision

Keep conditional LLM proposals in the experimental pipeline. Keep graph
repair, simplification, acceptance and fallback routing deterministic.
Use the combined continuation when evaluating a smaller fitted equation
together with the backup policy. Keep the backup-only comparison when
the scientific question requires the exact same primary. The published
freezes and earlier default behavior remain unchanged.

The main remaining risk is **poor but numerically valid** extrapolation.
After the changes, primary forecasts still accounted for 75.5% of total
loss. The worst system's mean was 2.85. A future comparison should
separate a numerical retry for integration disagreements from a change
in graph or fitting for persistent missing input evidence. A backup
cannot infer at issue time that a valid forecast is inaccurate.
