# Plan for a development comparison on the public validation events

27 December 2026 · **Draft for agreement. Nothing has been built, forecast or scored.** The
review of 27 December agrees to this comparison once every method, model, rule, budget
and failure policy is fixed. This page proposes all of them. Items marked ☐ are open.

**Question.** On schedules that no fit has seen, do discovered models forecast better than
a strong predictor that was trained without the mechanism clauses?

## What it can and cannot show

- 36 events: the four public validation events of the nine clean, named, hard packets.
- Their schedules and the generator are public, so anybody could compute the answers. The
  result is a **development result** and never a test. The private test stays closed.
- All 36 start at the shared nominal state and stay inside the fitted input range. They
  ask for new times, widths, rates and frequencies, and for no new start or larger
  command. The state-space model will probably be almost exact on six systems again. Those
  systems can then only show that a method is not worse.
- There are no withheld consequences. Their events belong to the test.
- **These events are not untouched.** The qualification of the benchmark simulated them
  and scored one simple linear input–output model on them. The numbers were part of the
  package of 25 December, so both developers could have seen them. The state-space
  baseline has never been fitted to, chosen on or scored on them, and its settings come
  from invented data. ☐ Orion: please state the same, or what differs, for every arm of
  the pipeline.

## Methods, fixed before the study is built

| Registered name | Model | Fixed by |
|---|---|---|
| `state_space` | the fit that was issued on 26 December for all 16 training events, unchanged | nine digests in `SEALED_MODELS.csv` |
| `linear` | the same for the linear model | nine digests in `SEALED_MODELS.csv` |
| `persistence` | the declared start | no model |
| ☐ pipeline arms | one model per system, fitted on all 16 events | ☐ digests from Orion |

Every registered method stays in all tables, also if it hands in nothing.

## Rules

1. **Check first.** An event counts if it passes the submission check. Nothing is clipped,
   repaired or replaced by another model.
2. **Error.** Mean squared error after time zero over the variance of all 16 clean fitting
   events with their starts. Equal weight per event, then per system.
3. **Report** the error of every system, its median and worst event, the median system,
   the mean over systems and over the seven equation families. A mean over an incomplete
   system is withheld. Paired differences use the events that both methods forecast.
4. **Beside the score:** valid forecasts beyond the largest possible value of an output.
5. **No pooling** with the 135 omitted events of the grouped halves or with the earlier
   144 events of the alternating halves.
6. One score, after all forecasts are sealed. No method is changed afterwards under the
   same name.

## Budget

**25 single-thread processor minutes per method and fitting set** on this Mac mini (Apple
M6, Python 3.12.16, NumPy 2.3.5), as the review proposes. This comparison has one fitting
set per system. With the grouped halves there are 27 sets, at most 11.25 hours per method.

- The limit covers everything that leads to the model: warm starts, model search, failed
  and rejected fits, internal folds and numerical checks.
- **The list of work is fixed before it starts and is done to the end.** The limit is used
  to size that list. An overrun is reported and nothing is cut. The reason is in the
  records of the baseline: a repeat of identical fits took between 3% and 28% longer per
  set, so a limit that stops a fit would make results depend on the load of the computer.
- Language-model calls, tokens, accelerator time and wall time are listed apart, for every
  method.

| Baseline, processor minutes per fitting set | First run | Second run |
|---|---|---|
| State-space model, largest set (A7, all events) | 20.0 + 0.3 for checks | 21.6 |
| State-space model, mean of 27 sets | 14.4 | 16.0 |
| Linear model, largest set | 3.6 | 3.9 |

☐ Agree on 25 minutes. ☐ Agree that a method that was already fitted states what it used
instead of being fitted again.

## Failures

- A model that diverges, breaks its constraint or misses the required accuracy (halving
  the step changes nothing by more than 0.001 SD) has failed that event.
- A failure of the computer or of a service is repeated and noted. It is never booked as a
  failure of the method.

## Order of work

| Step | Who | What | Published before the next step |
|---|---|---|---|
| 1 | all | agree on this page | this page with every ☐ settled |
| 2 | each developer | freeze all models | digests of all models |
| 3 | one person | build the study | digest of the study |
| 4 | each developer | forecast from the handout only | – |
| 5 | the same person | seal all hand-ins | digest of the hand-ins |
| 6 | the same person | score once | the three tables |

The tools exist and are tested on invented data. After step 2, in the agreed commit:

```bash
V="$HOME/custodian/validation-1"
python -m scripts.benchmark_expansion.custodian develop --study "$V/study" --handout "$V/handout" --methods state_space linear persistence pipeline
python -m scripts.state_space_baseline.issue forecast --run output/state-space-qualification-1 --handout "$V/handout" --output "$V/baseline"
```

Steps 5 and 6 are steps 3 and 4 of `docs/PHASE_C_CUSTODIAN.md`.
