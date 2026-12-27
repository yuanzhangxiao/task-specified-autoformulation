# Plan for a development comparison on the public validation events

27 December 2026 · **Draft for agreement. No model has been scored.** The review of 27
December agrees to this comparison once every method, model, rule, budget and failure
policy is fixed. This page proposes all of them. Items marked ☐ are open.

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

**What has been seen of these events so far:**

- The qualification of the benchmark simulated them and scored one simple linear
  input–output model on them. The numbers were part of the package of 25 December, so both
  developers could have seen them.
- **A test of the tools went too far.** On 27 December an agent that tested the tools built
  the study of these events in three folders. In one of them it let the sealed baseline
  forecast them and saw how many forecasts were valid: 36 of 36 for the state-space model
  and for persistence, 33 of 36 for the linear model. It reports that it saw nothing else
  of these forecasts and deleted them without scoring them. In another folder it scored
  copies of the true curves, to test the scorer. The models had been sealed on 26 December
  and are unchanged. The coverage of the baseline is therefore no longer a blind result.
- Apart from that, the state-space baseline has never been fitted to, chosen on or scored
  on them, and its settings come from invented data.
- ☐ Orion: please state the same, or what differs, for every arm of the pipeline.

## Methods, fixed before the study is built

| Registered name | Model | Fixed by |
|---|---|---|
| `state_space` | the fit that was issued on 26 December for all 16 training events, unchanged | nine digests in `configs/phase_c_expansion_state_space_models.csv` |
| `linear` | the same for the linear model | nine digests in the same file |
| `persistence` | the declared start | no model |
| ☐ pipeline arms | one model per system, fitted on all 16 events | ☐ digests from Orion |

Every registered method stays in all tables, also if it hands in nothing. The program that
issues the baseline's forecasts stops if a fit is not the one on the list.

## Rules

1. **Check first.** An event counts if it passes the submission check. Nothing is clipped,
   repaired or replaced by another model.
2. **Error.** Mean squared error after time zero over the variance of all 16 clean fitting
   events with their starts. Equal weight per event, then per system.
3. **Report** the error of every system, its median and worst event, the median system and
   the means over systems and over the seven equation families (`scores.csv`). A mean over
   an incomplete system is withheld. `paired.csv` compares two methods on the events that
   both forecast validly.
4. **Beside the score:** valid forecasts beyond the largest possible value of an output
   (`coverage.csv`).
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
  to size that list. An overrun is reported and nothing is cut. The reason is that
  processor time is no fixed amount of work on this computer, which has three kinds of
  cores. A repeat of identical fits took between 3% and 28% longer per set, and one fixed
  fit took 16 to 22 seconds in normal use and 33 to 66 seconds as a background job. A limit
  that stops a fit would make results depend on the load.
- **Every method also reports the time of one reference job**, measured at the same
  priority and beside the same other work as its own run
  (`python -m scripts.state_space_baseline.reference_job`, an invented fit of about 20
  seconds). Minutes are compared only together with it.
- Language-model calls, tokens, accelerator time and wall time are listed apart, for every
  method.

| Baseline, processor minutes per fitting set | First run | Second run |
|---|---|---|
| State-space model, largest set (A7, all events) | 20.0 + 0.3 for checks | 21.6 |
| State-space model, mean of 27 sets | 14.4 | 16.0 |
| Linear model, largest set | 3.6 | 3.9 |

The baseline ran six fits at a time at low priority. Its reference time was not measured.

☐ Agree on 25 minutes, fixed work and the reference job. ☐ Agree that a method that was
already fitted states what it used instead of being fitted again.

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
| 6 | the same person | score once | `result.json` and the tables |

The tools exist. After step 2, in the agreed commit and with the first line of
`docs/PHASE_C_CUSTODIAN.md`:

```bash
V="$HOME/custodian/validation-1"
python -m scripts.benchmark_expansion.custodian develop --study "$V/study" --handout "$V/handout" --methods state_space linear persistence pipeline
python -m scripts.state_space_baseline.issue forecast --run output/state-space-qualification-1 --handout "$V/handout" --output "$V/baseline"
```

Steps 5 and 6 are steps 3 and 4 of the same guide. The result calls itself a development
comparison and cannot be formal.
