# Plan for the comparison on the benchmark expansion

28 December 2026, benchmark v2.5 · **Draft for agreement. No external baseline and no
state-space model has been scored on a held-out event.** Items marked ☐ are open.

**Question.** On schedules that no fit has seen, do discovered models forecast better than
the published methods for equation discovery, and than a strong predictor that was trained
without the mechanism clauses?

There are two comparisons, with the same methods, models and rules:

| | Development comparison | Final test |
|---|---|---|
| Events | the 36 public validation events, four for each of nine systems | six fresh forecast events for each system, with controls and challenges |
| Known before | schedules, generator and so the answers | nothing: a public random number draws them after all models are published |
| New starts and larger commands | none | yes |
| Withheld consequences | none, their events belong to the test | yes |
| Kind of result | development result | formal result |
| Guide | the commands at the end of this page | [Guide to the final test](PHASE_C_FINAL_TEST.md) |

The state-space model will probably be almost exact on six systems of the development
comparison. Those systems can then only show that a method is not worse.

## What has been seen of the 36 public events

- The qualification of the benchmark simulated them and scored one simple linear
  input–output model on them. The numbers were part of the package of 25 December.
- **Our own pipeline has been scored on them before, in several studies.** The mean errors
  of its two arms are published as 0.007246 (`orion_algorithm_static`) and 0.008992
  (`orion_hybrid_static`). Its decisions were sealed before each score, but the developers
  have known these results since. For the pipeline this comparison is a disclosed repeat.
- On 27 December an agent that tested the tools let the sealed baseline forecast them and
  saw how many forecasts were valid: 36 of 36 for the state-space model and for persistence,
  33 of 36 for the linear model. It deleted the forecasts without scoring them.
- Apart from that, no external baseline and no state-space model has been fitted to, chosen
  on or scored on them.

**The final test is the comparison that counts.** The development comparison is a rehearsal
with real models and is reported as such.

## Methods

A name ends in the repetition and the budget, for example `pysr.s0.common`. A method with a
language model names it: `llm_sr.gemma-4-31b-it.s0.common`.

| Method | Repetitions | Fitted on | Budget known |
|---|---|---|---|
| `sindy` | 1, it is deterministic | 12 events, chosen on 4 | yes |
| `pysr` | 3 | 12 events, chosen on 4 | yes |
| `spec_sindy`, `d3`, `hdtwingen`, `llm_ode`, `llm_ode_published_prompt`, each with three language models | 3 | 12 events, chosen on 4 | yes |
| `llm_sr`, `llm_sr_expression`, each with three language models | 3 | all 16 events | yes |
| `state_space`, `linear` | 1 | all 16 events | reported, not limited |
| `persistence` | – | no model | – |
| `orion_algorithm_static`, `orion_hybrid_static` | 1 | all 16 events | historical, not metered |
| ☐ the pipeline with the three language models | 3 | all 16 events | ☐ Orion |

- **Language models:** `gpt-oss-120b`, `gemma-4-31b-it` and `qwen4-35b-a3b` with its thinking
  turned off, for every method that uses one. The primary comparison is the one with
  `gpt-oss-120b`. The other two show whether a conclusion depends on the model.
- The external baselines are 603 searches with 1,206 records in 134 entries: 225 searches
  with `gpt-oss-120b` or without a language model, and 189 for each of the other two models.
  Settings, budgets and failures are described in `docs/EXPANSION_EXTERNAL_BASELINES.md` on
  the branch `expansion-external-baselines`.
- The hybrid arm of December used cached sketches of Qwen3.8-27B. It stays a historical
  entry and is not part of the matched comparison of language models.
- Each row of the pipeline is checked before it is announced: the digest of the file, the
  seal of the result and the digest of the selected fit, which has to be the one that its
  strategy names as the forecast. Seven of the nine systems have the same fit in both arms.
- **Every announced entry stays in all tables**, also if it hands in nothing.

## Two budgets from one run

Every external baseline runs once to its published end and logs its processor time.

- **`published`**: the method's own choice at the end of its published search.
- **`common`**: the choice that the same search would have made with 25 processor minutes
  per packet, including the step that turns the search into a model.

The 25 minutes are defined on the Mac mini (Apple M6). The reference job takes 19.34 s there
and 50.52 s on Jetstream2, so the limit is 65.305 minutes of one Jetstream2 processor.

- **Methods that were finished before this rule are historical references.** The table with
  the common budget lists them apart, with what is known. For the largest packet the
  state-space model took 20.3 and 21.6 processor minutes in two runs. The fits of the two
  arms of the pipeline took at most 12.85 and 10.53 minutes per packet by their timers, which
  leave out parts of the workflow.
- Reported apart for every method: processor time of the search and of the last step, work
  that was done twice, wall time, requests, tokens and answers that were cut off.

## Rules

1. **Check first.** An event counts if it passes the submission check. Nothing is clipped,
   repaired or replaced. **A forecast that does not come from the method's own model has
   failed**, also if the method marks it as a fallback.
2. **Accuracy.** An independent second solution lies within 0.001 training SD at all times.
   Otherwise the event has failed. Models with a fixed grid give the same numbers twice.
3. **Error.** Mean squared error after time zero over the variance of all 16 clean fitting
   events with their starts. Equal weight per event, then per system.
4. **Repetitions are averaged** within a method and a system. No repetition is chosen by its
   error, and none is left out. If one of them has a failed event, the mean is withheld. The
   median over the repetitions counts it as infinite.
5. **Report** coverage first, then the error of every system, the mean over the systems, the
   median system and the worst event. Two methods are compared on the events that both
   forecast validly, after averaging the repetitions event by event.
6. No method is ever replaced by the best of several for a system, not among budgets, not
   among language models and not among the arms of the pipeline.
7. **No pooling** with the 135 omitted events of the grouped halves or with the earlier 144
   events of the alternating halves.
8. One score, after all forecasts are sealed. No method is changed afterwards under the same
   name.

A failure of a computer or of a service is repeated and noted. It is never booked as a
failure of the method.

## Order of work

What happened so far, in Hawaii time, all in 2026:

| Date | What |
|---|---|
| 26 December | state-space and linear models fitted and sealed |
| 27 December, 17:20 | training decisions of the pipeline's two historical arms locked, afterwards scored on the 36 public events |
| 28 December, 9:32 | external baselines with `gpt-oss-120b` started |
| 28 December, 16:28 | external baselines with Gemma 4 and Qwen4 started |

What follows:

| Step | Who | Published before the next step |
|---|---|---|
| 1 | all agree on this page | this page with every ☐ settled |
| 2 | each developer freezes the models | lists with the digests of all models |
| 3 | development comparison | digests of the study and of the hand-ins, then the result |
| 4 | announcement of the final test, with the same models | announcement and time stamp |
| 5 | the final test, as the guide says | digests, then the result |
| 6 | another person repeats step 5 | whether all digests are the same |

No model may change between steps 3 and 4. A change after the development comparison would
use its result, so it gets another name and says so.

The commands of step 3, in the agreed commit and with the first line of the guide. The file
`methods.txt` holds one name per line.

```bash
V="$HOME/development-comparison"
python -m scripts.benchmark_expansion.custodian develop --study "$V/study" --handout "$V/handout" --methods @methods.txt
python -m scripts.state_space_baseline.issue forecast --run output/state-space-qualification-1 --handout "$V/handout" --output "$V/baseline"
```

Afterwards the steps 6 and 7 of the guide seal and score the hand-ins. The result calls
itself a development comparison and cannot be formal.

## Open items

- ☐ Orion: agree with the final test drawn from a public random number, instead of a
  custodian. The project lead agreed on 28 December.
- ☐ Orion: the entries of the pipeline with the three language models, their number of
  repetitions, and how their processor time is measured.
- ☐ Orion: the list of the pipeline's models with `entry`, `packet`, `sha256` and `program`,
  the commit and command that forecast with them.
- ☐ All: a date for the announcement. The last external baseline ends between 2 and 6 January.
