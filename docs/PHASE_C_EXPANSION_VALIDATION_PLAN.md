# Plan for the comparison on the benchmark expansion

1 January 2027, benchmark v2.5 · **Draft for agreement. No external baseline and no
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
language model names it: `llm_sr.gemma-4-31b-it.s0.common`. Repetitions are numbered from 0
without a gap, and every budget of a method has the same number of them.

| Method | Repetitions | Fitted on | Budget known |
|---|---|---|---|
| `sindy` | 1, it is deterministic | 12 events, chosen on 4 | yes |
| `pysr` | 3 | 12 events, chosen on 4 | yes |
| `spec_sindy`, `d3`, `hdtwingen`, `llm_ode`, `llm_ode_published_prompt`, each with three language models | 3 | 12 events, chosen on 4 | yes |
| `llm_sr`, `llm_sr_expression`, each with three language models | 3 | all 16 events | yes |
| `sindy_autoencoder`, `latent_ode`, the two with hidden states | 3 | 12 events, chosen on 4 | yes |
| `state_space`, `linear` | 1 | all 16 events | reported, not limited |
| `persistence` | – | no model | – |
| **`orion_static`, our pipeline**, with each of the three language models | 3 | all 16 events | yes |
| `orion_algorithm_static`, `orion_hybrid_static` | 1 | all 16 events | historical, not metered |

- **Language models:** `gpt-oss-120b`, `gemma-4-31b-it` and `qwen4-35b-a3b` with its thinking
  turned off, for every method that uses one. The primary comparison is the one with
  `gpt-oss-120b`. The other two show whether a conclusion depends on the model.
- The external methods are 657 searches with 1,314 records in 146 entries: 225 searches
  with `gpt-oss-120b` or without a language model, 189 for each of the other two models, and
  54 of the two methods with hidden states. Settings, budgets and failures are described in
  `docs/EXPANSION_EXTERNAL_BASELINES.md` on the branch `expansion-external-baselines`.
- **The two methods with hidden states were added on 1 January.** They belong to our study
  of the reactor in November and were missing here, which the project lead noticed on 31
  December. Nobody had scored an external baseline on a held-out event by then. The SINDy
  autoencoder finds equations and is the tenth external baseline of the rule below. The
  latent ODE is a network without equations. It stands beside the state-space model.
- **The pipeline** asks a language model four times for possible process graphs, fits up to
  40 starts, and revises the graphs by fixed rules with up to 20 more. Its 81 fits give 162
  records in 18 entries. `docs/PHASE_C_MATCHED_FUNCTION_PLAN.md` on the branch
  `codex/prefit-aces-v1` registers them (commit `8cf93ea6`). Revising a graph with the
  language model, and asking it for new functions after the fit, are other experiments and
  not part of these entries. The fits were finished on 29 December. Orion's list with all 20
  entries of the pipeline has the SHA-256 `bb0b2439…314`, and its forecast program is at commit
  `385fcfbe`. The command of the announcement reads it, and the digests of all 99 models
  follow from their content.
- **Its two arms of December are historical.** One used no language model, the other cached
  sketches of Qwen3.8-27B. Seven of the nine systems have the same fit in both. Their list
  names the digest of a small record with everything that a forecast needs. That record holds
  the digests of the original result and of its selected fit, which Orion compared.
- **Every announced entry stays in all tables**, also if it hands in nothing.

## Two budgets from one run

Every external baseline runs once to its published end and logs its processor time.

- **`published`**: the method's own choice at the end of its published search.
- **`common`**: the choice that the same search would have made with 25 processor minutes
  per packet, including the step that turns the search into a model.

The 25 minutes are defined on the Mac mini (Apple M6). The reference job takes 19.34 s there
and 50.52 s on Jetstream2, so the limit is 65.305 minutes of one Jetstream2 processor.

- **The pipeline is measured on the Mac mini itself**: one fresh process from its first
  import to the finished model, and every processor second of the program that asks the
  language model as one more second. One fit serves both budgets. If it needed more than
  1,500 s, there would be no model for the common budget. All 81 stayed below, the longest
  with 1,194 s, so the pipeline has the same models under both budgets. Six fits ran at a
  time, and a second of a busy computer does less work than one of the idle computer that
  defines the limit. This can only have hurt the pipeline.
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
   error, and none is left out. **A mean is withheld if anything in it is missing. A median, a
   lowest and a highest value count what is missing as infinite.** This holds for events,
   systems and repetitions.
5. **Report** coverage first, then the error of every system, the mean over the systems, the
   median system and the worst event. Two methods are compared on the events that both
   forecast validly, after averaging the repetitions event by event. Valid events in which
   nothing ever moves are counted, and the log of such a method is read: this can be a
   fallback that nobody marked.
6. No method is ever replaced by the best of several for a system, not among budgets, not
   among language models and not among the arms of the pipeline.
7. **No pooling** with the 135 omitted events of the grouped halves or with the earlier 144
   events of the alternating halves.
8. One score, after all forecasts are sealed. No method is changed afterwards under the same
   name.

A failure of a computer or of a service is repeated and noted. It is never booked as a
failure of the method.

## What decides, fixed before the announcement ☐

Without this section somebody could choose the most convenient number afterwards. Orion
agreed on 29 December and asked for four clarifications, which are included here. ☐ The
project lead.

1. **The primary comparison** is `orion_static.gpt-oss-120b` against each of the ten external
   baselines, which also use `gpt-oss-120b` if they need a language model. The common budget
   comes first, because all methods then had the same processor time. The published budgets
   stand beside it and show whether the limit hurt a baseline. ☐ Orion agreed to nine
   baselines, before the SINDy autoencoder was added.
2. **The error of a method on a system** is the mean over the events within one repetition,
   then the median over the repetitions: the column `median_nmse` of `repetitions.csv`. A
   repetition that misses an event counts as infinite there, and the mean over the
   repetitions (`nmse`) is withheld.
3. **We write "better than" a baseline only if, with each of the two budgets, the pipeline has
   the lower error on at least eight of the nine systems and the lower median over the nine
   systems.** Each median is taken over the nine errors of one method, so the two can belong
   to different systems. In every other case we report the numbers without these words.
   "Better than all baselines" needs this for each of the ten.
4. **This is a convention for this suite and no test of significance.** For eight wins and one
   loss a two-sided sign test gives p = 0.039, but only if the nine systems were independent
   and without ties. A1 and A5 have the same kind of equations, and so have A2 and A4. So the
   count over the seven families stands beside it. Budgets, events, repetitions and baselines
   are no independent confirmations. Whoever wants a statistical claim about single baselines
   has to correct for ten comparisons, and then only nine wins of nine are enough (p =
   0.0039, below 0.05/10).
5. **Near ties are shown.** The table gives the difference between the roots of the two
   errors, in training SD. Two solutions of one model may differ by 0.001 training SD, which
   moves such a root by the same amount at most. So a difference above 0.002 is called clear.
   If fewer than eight wins are clear, the text says so. Errors that agree to six digits are
   equal, and nobody wins such a system.
6. **Every loss is reported**, also where a mean is withheld or the two methods have no valid
   event in common.
7. **The scorer applies this rule itself.** `decision.csv` has one row for each baseline and
   budget: coverage first, then all counts, both medians and the verdict.
   `decision_by_system.csv` holds the errors behind it. Both tables show the other two language
   models as well. The rule stands in the announcement with all names. A list of models in
   which one of these methods is missing is refused, and no later correction of the code can
   change the rule.
8. **The averages over events that both methods forecast** answer another question and decide
   nothing. They are `first_mean_by_system_nmse` and `second_mean_by_system_nmse` in
   `paired.csv`, beside the numbers of events and systems on which they rest.
9. **Withheld consequences:** the share of informative withheld components that match, over all
   repetitions. A failed component counts as not matched. The table is
   `consequences_over_repetitions.csv`.
10. Everything else, such as the state-space model, the latent ODE, the historical arms, the
    other language models and the strata by start and command, is described and decides
    nothing.

## Order of work

What happened so far, in Hawaii time, all in 2026:

| Date | What |
|---|---|
| 26 December | state-space and linear models fitted and sealed |
| 27 December, 17:20 | training decisions of the pipeline's two historical arms locked, afterwards scored on the 36 public events |
| 28 December, 9:32 | external baselines with `gpt-oss-120b` started |
| 28 December, 16:28 | external baselines with Gemma 4 and Qwen4 started |
| 28 December, 23:38 | entries of the pipeline registered, its fits started afterwards |
| 31 December | the project lead asks for the two methods with hidden states, and keeps the pipeline open |

What follows:

| Step | Who | Published before the next step |
|---|---|---|
| 1 | all agree on this page | this page with every ☐ settled |
| 2 | each developer freezes the models | lists with the digests of all models |
| 3 | development comparison | digests of the study and of the hand-ins, then the result |
| 4 | announcement of the final test, with the same models | announcement and time stamp |
| 5 | the final test, as the guide says | digests, then the result |
| 6 | another person repeats step 5 with one command. ☐ Orion repeats the forecasts of the external baselines, and Claude Code those of the pipeline | what `repeat` prints |

No model may change between steps 3 and 4. A change after the development comparison would
use its result, so it gets another name and says so.

The commands of step 3, in the agreed commit and with the first lines of the guide. The file
`methods.txt` holds one name per line. It lies outside the checkout, because the commands
refuse a checkout with files that do not belong to it.

```bash
V="$HOME/development-comparison"
python -m scripts.benchmark_expansion.custodian develop --study "$V/study" --handout "$V/handout" --methods "@$V/methods.txt"
python -m scripts.state_space_baseline.issue forecast --run output/state-space-qualification-1 --handout "$V/handout" --output "$V/baseline"
```

Afterwards the steps 6 and 7 of the guide seal and score the hand-ins. The result calls
itself a development comparison and cannot be formal.

## Open items

- **Settled:** the final test is drawn from a public random number instead of by a custodian.
  The project lead agreed on 28 December and Orion on 29 December. Orion has reviewed
  neither the cryptographic part nor a complete draw.
- ☐ The project lead: the section "What decides".
- ☐ The project lead: the limit of 1,760 tokens for an answer to the pipeline. It cut off 59 of
  the 108 answers of `gpt-oss-120b`, whose thinking counts, but only one of Gemma 4 and none of
  Qwen4. 45 proposals of `gpt-oss-120b` could be used, against 102 and 106. D3 and HDTwinGen
  have a limit of 8,192 tokens here, and LLM-SR one of 4,096. Orion would keep the registered
  limit and read it as a choice of resources. Claude Code would raise it for the primary
  entry before the announcement and show the present runs beside it.
- ☐ **The pipeline is not frozen** (project lead, 31 December). Its ablations are added when
  it is. So the lists of 29 December may not be the last ones, and the announcement has to
  wait for the new ones: only announced entries are scored.
- ☐ Orion: the SINDy autoencoder as the tenth baseline of the rule.
- ☐ Orion and Claude Code: who repeats which forecasts (step 6).
- ☐ All: a date for the announcement. The last external baseline ends about 4 January.
