# External baselines on the benchmark expansion

28 December 2026 · **All three runs work from frozen plans:** the one with gpt-oss-120b since 28
December, those with Gemma 4 and Qwen4 since 29 December (UTC). Orion reviewed the settings on
28 December; what that review changed is marked with (review).

Nine external baselines run on the nine clean, named, hard packets of benchmark expansion
v2.4. This page says what each method gets, what it may use, how its model is read at two
budgets and how it answers a study. The searches read training events only.

## Methods and settings

Every setting of a search is the one of the frozen plan that the method had in Phase B or
C. A test compares each plan with its source (`tests/test_expansion_baselines.py`).

| Method | Published search, kept | What differs from the publication |
|---|---|---|
| `sindy` | thresholds are always tuned | 12 thresholds; library of constant, linear, pairwise products, tanh |
| `spec_sindy` | our own variant | one model request adds up to 8 library terms; repeated up to four times if the reply cannot be read |
| `pysr` | 100 iterations, expressions up to 30 nodes (defaults of PySR 1.5.9) | operators + − × ÷, tanh, exp, neg; one thread |
| `d3` | 20 generations, 16 best models shown back, temperature 0.7 | equations instead of executed code |
| `hdtwingen` | the same loop with its own prompts | networks are declared in a fixed form |
| `llm_ode` | 200 iterations, 4 islands | the description of the task is added to the prompt |
| `llm_ode_published_prompt` | 200 iterations, 4 islands | nothing but the model |
| `llm_sr` | 10,000 samples per output, 10 islands, temperature 0.8 | replies of up to 4,096 tokens |
| `llm_sr_expression` | the paper's ablation without programs; its code is not released | our reconstruction, same settings |

- All methods with a language model use a model of the free Jetstream2 service instead of
  the models of their papers. See "Language models" below.
- PySR had 40 iterations in Phase B and C and returns to its default of 100.
- Three independent runs per method and packet. PySR, D3 and HDTwinGen take a seed. LLM-SR
  and LLM-ODE have none, so every run samples afresh. SINDy is deterministic and runs once.

## Language models

The seven methods with a language model run once with each of three models. Every model is
asked the same way by all methods (`src/autoformalism/rebuttal/hosted_models.py`). Prompts,
answer limits, temperatures and searches stay as they are.

| Model | Setting | Reason |
|---|---|---|
| `gpt-oss-120b` | as served | the first run |
| `gemma-4-31b-it` | as served | it answers without thinking first |
| `qwen4-35b-a3b` | reasoning effort `none`, at most eight requests in flight per run | it thinks beyond the published answer limits, and the service refuses more requests at once |

- These are the models and settings of the pipeline. `configs/discovery_language_models_v1.json`
  is a copy of its settings file, and a test compares the two.
- Two interfaces are in use. LLM-ODE's ignores the template switch `enable_thinking=false`
  without saying so, therefore Qwen4 gets an effort of `none`, which both obey. The pipeline
  sends the switch. For chat completions the two do the same: the server counts 80 prompt
  tokens with either and 79 without, and no answer thinks. Measured on 28 December with an
  invented problem.
- No method sends a seed to the service. Every model then gives new answers to the same
  request, also Gemma, which repeats its answer exactly if a request has a seed. So the three
  runs of a method are independent. gpt-oss-120b and Qwen4 do not repeat an answer even with a
  seed and temperature 0, so no seed could make a run repeatable.
- Gemma's server refuses a name with both a pattern and a length limit. The limit then goes
  into the pattern, which allows the same names.
- **Some answers are lost, more of them with the two new models.** D3, HDTwinGen and
  Spec-SINDy ask for a strict answer format. With it, Gemma and Qwen4 now and then write
  blanks, or the same entry again and again, until they reach the limit. In requests of D3 and
  HDTwinGen that was 24 of 288 answers for Gemma, 4 of 48 for Qwen4 and 1 of 360 for
  gpt-oss-120b. The server accepts an option against blanks, but it has no effect. LLM-SR lost
  21 of 480 answers of Qwen4 at its limit of 4,096 tokens, and none of Gemma.
- A lost answer is used up and not asked for again. This is the rule of the first run, and it
  holds for every model. `effort` counts the answers that were cut off.
- A run belongs to one model and has its own plans, logs and models. Every entry names its
  model, for example `llm_sr.gemma-4-31b-it.s0.common`.
- The service can replace a model at any time, and its revision cannot be verified. Two
  models can run beside each other on one machine if their processors differ.

## Data

- A packet holds 16 training events. A method that chooses among models by held-out error
  fits 12 of them and chooses on the other four, the same four for every such method.
- **The four were chosen from the public schedules alone, before any baseline ran.** They
  are four prespecified schedules per packet, and all their command levels lie inside the
  range of the other twelve.
  The undisturbed run and all runs with a shifted start are fitted. The list is
  `configs/expansion_baseline_inputs_v1.json`.
- LLM-SR has no such step and fits all 16 events. For it, `check` on the four events is a
  check within its training data.
- Derivatives are estimated from the data, as in Phase C: `numpy.gradient` for SINDy, PySR
  and LLM-SR, fourth-order differences for LLM-ODE. D3 and HDTwinGen fit the change from one
  sample to the next.

## LLM-SR keeps its best program that can be computed in a forecast

LLM-SR gives a program all rows of all runs at once and scores it against rates that are
central differences, so every label holds a piece of the next sample. A program that looks
at later rows fits such labels better, and it is useless in a forecast. The project lead
decided on 28 December, before the searches, that LLM-SR then keeps the best program that
can be computed. Phase C had counted such a program as a failure.

- The samples are taken in the order of LLM-SR's own scores. As in a forecast, a program
  gets one training run, and of that run the rows up to some row. It is passed over if the
  true later rows would change one of its values, if it does not run, or if a value is not
  finite. Accuracy plays no part.
- **The program always gets a table as long as LLM-SR's own**, in this test and in every
  forecast: the rows so far, then copies of the present row. Some programs need that. A delay
  of five rows stops on four, and the weights of a filter can depend on the number of rows.
  The copies hold nothing that is not known yet.
- The first row of a run is not compared. A difference between rows has nothing before it
  there, and many programs take the row after it.
- Some programs look ahead only with certain coefficients, and LLM-SR throws its coefficients
  away. So each program first gets LLM-SR's own fit again, which has to end at the recorded
  score. It is tried at about 70 rows of every run, among them the first five and those right
  before the largest changes of an input.
- Programs with exactly the same score compute the same values, so one of them stands for
  all. `audit` fits 50 random others of every search and says how many are usable after all.
- LLM-SR is charged with all looks and with the fit of the program it keeps, also if no
  program is usable. The other fits repeat what the search was charged with. They are listed
  with their seconds and not charged (review).
- Every call of a program starts from its text, so nothing is carried from one call, or one
  forecast, to the next.
- Every frozen model holds LLM-SR's own first choice with its score and what is wrong with
  it, the score and the rank of the program to keep, and how many better ones were passed
  over for each reason (review).
- A few programs do not run in our confined process although they ran in LLM-SR's, most of
  them because our list of allowed names refuses a name. If one is better than the program to
  keep and no program with the same score runs, `freeze` stops and names all of them. A person
  reads them, and `configs/expansion_baselines/llm_sr_read_by_hand.json` says what they found.

The search itself is untouched, so LLM-SR may spend many samples on programs that look
ahead.

## Two budgets from one run

Every search runs to its published end and writes down its processor time after each
finished piece of work: a threshold, a generation, an iteration, a sample.

- **`published`**: the method's own choice at the end.
- **`common`**: the choice that the same search would have made with 25 processor minutes
  per packet. It is the latest state of the search that fits into the budget together with
  the step that turns it into a model: LLM-ODE's comparison of whole systems, LLM-SR's looks
  and fit. That step is really done and timed. **The states are tried one by one from the
  latest, and none is left out**, because the step can take longer for an earlier state
  (review).
- With two outputs, LLM-SR's two searches get half of the budget each, also if one of them
  ends early (review). A search that has not paid for its first line has no sample (review).
- Waiting for the language model costs nothing. Every frozen model lists the seconds of the
  search and of the finishing step. `effort` lists requests, failed requests, answers, cut-off
  answers, tokens and hours for every search.
- Three repetitions are averaged within a method and a packet. No repetition is chosen by its
  error.
- **The 25 minutes are defined on the Mac mini.** The reference job of the benchmark took
  19.3 s there and 50.5 s on Jetstream2, so the limit is 65.3 minutes of one Jetstream2
  processor (`configs/expansion_baselines/budget.json`).

If PySR's search alone were longer than the limit, it could not be read this way and would
run once more with the limit as its own time limit.

## Failures

- `failed` means that the method itself found no model, for example because no SINDy
  threshold passes a rollout. All its events then count as failed.
- While SINDy and PySR choose a model, a rollout of more than 60 processor seconds has
  failed; for LLM-ODE it is 30 seconds. SINDy and PySR had no such limit before, and one
  stiff model could use up the whole run.
- **Nothing else is booked as a failure of the method.**
  - Every search waits up to a week for the service to come back.
  - A search that an outage, a full disk or a broken reply ended is repeated.
  - What repeating cannot cure is listed for a person: an error of the program around a
    method, a run that reached its safety limit, or a program of LLM-SR that our list of
    allowed names refuses although it ran in LLM-SR's own evaluator.
- The list of models has a remark where SINDy got no designed terms because no reply could
  be read, or where D3 or HDTwinGen lost generations to errors of the service.

## Forecasts

`freeze` writes one sealed file per model and a list of all digests. The list goes into the
announcement of the final test, which benchmark v2.5 draws from a public random number
afterwards. It also names the commit and the command that forecast, so that others can repeat
every forecast. A file names the code that read the search, the budget, the plan
and the digest of the time logs. **Another reader, budget or search is refused in the same
folder** (review). `forecast` reads these files and the handout of a study and writes files
in the submission format of the benchmark. An entry is a method with a seed and a budget,
such as `pysr.s1.common`.

- Equations are solved with linear inputs between the knots at a relative accuracy of 1e-9,
  by RK45 and, if that fails, by Radau. An overflow inside an expression is infinite, as in
  the methods' own arithmetic, so `1 / (1 + exp(x))` is 0 for a large `x`.
- **Every solution needs a second one within 0.001 training standard deviations** at all
  times (review). The second one has tolerances a hundred times wider, and if that differs,
  a hundred times narrower. Otherwise the event has failed. Models with a fixed grid are run
  twice and have to give the same numbers.
- D3's and HDTwinGen's changes are added from sample to sample, as they were fitted.
- **A program of LLM-SR that reads the rows so far runs as it is, along the grid of its
  training runs**, on these rows and copies of the present one. In Phase C such programs
  were rewritten by hand as differential equations. Here nobody rewrites a model. If a
  program needs the present row only, it is solved like an equation. Because of its long
  table, a program along the grid may take 1,200 seconds.
- A rollout of more than 300 seconds, for both solvers and the second solution together
  (review), or with a value that is not finite has failed. Nothing is clipped or replaced.

## Commands

On Jetstream2, from a clean checkout, with the packets at `~/af/release/expansion-packets-v2.4`:

```bash
export PYTHONPATH="$PWD/src"
~/af/venv/bin/python scripts/expansion_baselines.py stage --packets ~/af/release/expansion-packets-v2.4/primary-packets --output ~/af/release/expansion-baselines-v1
bash scripts/jetstream/run_expansion_baselines.sh expansion-baselines-smoke-1 configs/expansion_baselines/smoke 0-15:programs,expressions,short
~/af/venv/bin/python scripts/expansion_baselines.py status --run ~/af/runs/expansion-baselines-smoke-1 --release ~/af/release/expansion-baselines-v1 --long
```

Every worker owns one processor and takes the kinds of work it is told to take, in that
order: `programs` (LLM-SR's program form), `expressions` (its expression form), `short` (all
others). LLM-SR stops a program after 30 seconds of wall time, so no two program searches
may share a processor. Limits on rollouts count processor time and do not depend on what
else a processor does. The launcher refuses to start if a kind of work has no worker, if
the disk has less than 7 GB per run, or if another run uses one of the processors. Repeating the
launch continues an interrupted run. `run_expansion_baselines.sh --stop NAME` stops a run;
LLM-SR and LLM-ODE cannot resume, so their unfinished searches start again afterwards.

`check` runs every final model on the four held-out training runs and compares the error
with the one that its campaign wrote down. LLM-SR's campaign rolls out its best program of
all, so there is nothing to compare if that one was passed over.

## The full runs

| Language model | Run | Start (UTC), commit | Server | Workers |
|---|---|---|---|---|
| gpt-oss-120b, also SINDy and PySR | `expansion-baselines-v1` | 28 December, 19:32, `2ad2eed1` | first | `0-12:programs,short 13x15:expressions 14-15x3:short,expressions` |
| Gemma 4 31B | `expansion-baselines-v1-gemma-4-31b-it` | 29 December, 02:28, `04980383` | second | `9-14:programs,short 15x6:expressions,short 15x3:short,expressions` |
| Qwen4-35B-A3B | `expansion-baselines-v1-qwen4-35b-a3b` | 29 December, 02:27, `04980383` | second | `0-7:programs,short 8x6:expressions,short 8x2:short,expressions` |

Both servers are m3.large instances of Jetstream2 with 16 processors of the same type (AMD
EPYC-Milan) and the same package versions. The second one was built from the list of versions
that the first one had recorded (`setup_freeze.txt`). Its staged inputs have the same digest,
and it does the reference job in 49.7 s idle and in 49.3 to 50.6 s on all processors at once
(the first: 50.5 s, and 50.0 to 50.9 s). So both use the same limit of 65.3 minutes. A run
starts with, for example,

```bash
bash scripts/jetstream/run_expansion_baselines.sh expansion-baselines-v1 configs/expansion_baselines/full 0-12:programs,short 13x15:expressions 14-15x3:short,expressions
```

A run writes models as soon as a search ends, with the code of its start. Those are interim
models. The code of the first run does not even know the rule for LLM-SR yet. **The final
models come from one later commit**, for all methods and all three runs at once, into the
folders `models-final`, and the digests of those lists are the ones to publish.

### The pace of Qwen4, and a second runner

All three runs wait for the service most of the time. It takes every request for gpt-oss-120b
and Gemma 4, but not for Qwen4: on 29 December, 17:00 UTC, it refused about one request in
five with status 429, although the run keeps to eight at once, and it answered about 1,240
per hour. A refused request only costs time, because it is sent again. At this pace the run
would end on 5 or 6 January. By then only LLM-SR's programs are left, eight at a time. They
spend half of their time on the processor, so some of the eight places stay empty.

Therefore a second runner joins the run as soon as the one with Gemma has ended. It has the
same checkout, commit and plans, and takes LLM-SR's programs only, on the seven processors
that are free by then, still one search per processor:

```bash
python scripts/expansion_baselines.py work --release ~/af/release/expansion-baselines-v1 --run ~/af/runs/expansion-baselines-v1-qwen4-35b-a3b --methods llm_sr --workers 9-15:programs
```

Both runners share the locks of the searches and the eight places for requests. A search that
one of them does is refused to the other before it touches anything. After five tries the
other one calls it LOST in its own log, which says nothing about the search. So when both have
ended, the start command is repeated once, and `status` has to count every search as done.

The service is closed on 5 January from 7:00 to 19:00 Eastern Time. The searches wait up to a
week for it and then go on. The two servers are not affected.
