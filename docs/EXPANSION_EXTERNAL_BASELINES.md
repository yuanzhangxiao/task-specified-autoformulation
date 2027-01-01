# External baselines on the benchmark expansion

1 January 2027 · **All runs work from frozen plans:** the one with gpt-oss-120b since 28
December, those with Gemma 4 and Qwen4 since 29 December, and the one of the [two methods with
hidden states](#two-methods-with-hidden-states) since 1 January (UTC). Orion reviewed the
settings of the first nine methods on 28 December; what that review changed is marked with
(review).

Ten external baselines and a latent neural ODE run on the nine clean, named, hard packets of
benchmark expansion v2.4. This page says what each method gets, what it may use, how its model
is read at two budgets and how it answers a study. The searches read training events only.

## Methods and settings

Every setting of a search is the one of the frozen plan that the method had in Phase B or
C. Tests compare each plan with its source (`tests/test_expansion_baselines.py` and
`tests/test_expansion_hidden.py`).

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
| `sindy_autoencoder` | losses, weights, network and epochs of the publications | inputs in the equations and in the windows; the threshold is tuned |
| `latent_ode` | none to follow: a common neural ODE with 2, 4 or 8 hidden states | no equations, so it stands beside the state-space model |

- All methods with a language model use a model of the free Jetstream2 service instead of
  the models of their papers. See "Language models" below.
- PySR had 40 iterations in Phase B and C and returns to its default of 100.
- Three independent runs per method and packet. PySR, D3, HDTwinGen and the two methods with
  hidden states take a seed. LLM-SR and LLM-ODE have none, so every run samples afresh. SINDy
  is deterministic and runs once.

## Language models

The seven methods with a language model run once with each of three models. Every model is
asked the same way by all methods (`src/autoformalism/rebuttal/hosted_models.py`). Prompts,
answer limits, temperatures and searches stay as they are.

| Model | Setting | Reason |
|---|---|---|
| `gpt-oss-120b` | as served | the first run |
| `gemma-4-31b-it` | as served | it answers without thinking first |
| `qwen4-35b-a3b` | reasoning effort `none`, a limit on the requests in flight | it thinks beyond the published answer limits, and the service refuses what is too much at once |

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

## Two methods with hidden states

Both belong to our study of the reactor in November and were missing here. The project lead
asked for them on 31 December. They use no language model.

- **`sindy_autoencoder`** finds equations for states that nobody measured. An encoder turns
  the last samples into a few coordinates, and sparse polynomials of degree two say how these
  change. The first coordinates are the measured outputs, the others are hidden. It is the
  SINDy autoencoder (Champion, Lusch, Kutz and Brunton, PNAS 2019) on time-delay coordinates
  (Bakarji, Champion, Kutz and Brunton, Proc. R. Soc. A 2023). It is the tenth external
  baseline.
- **`latent_ode`** is a network for the rates of the outputs and of some hidden states, with
  another network for the hidden start. It gives no equations. It stands beside the
  state-space model and shows how well a model forecasts without any mechanism.

The settings are those of the frozen plans of the reactor study,
`configs/cstr_hard_sindy_autoencoder_v1.json` and `configs/latent_ode_intervention_v1.json`.
What differs was settled before any packet was fitted, on the five invented systems on which
the state-space model was developed (`scripts/state_space_baseline/development.py` on the
branch `benchmark-expansion-v2.5`):

| | Reactor study | Here | Reason |
|---|---|---|---|
| The autoencoder's two networks read | past outputs | past outputs and past inputs | an input can act on an output at once, and past outputs alone cannot tell this from a hidden state |
| Its threshold for coefficients | 0.1 | 0.1, 0.03 or 0.01, chosen on the held-out events | SINDy's threshold is tuned as well |
| Its forecasts start | close to the first reading | exactly at it | the benchmark demands it |
| Steps of the latent ODE | 2,000 | 6,000 | its error was still falling |
| Outputs of the latent ODE that the task calls positive or never negative | not treated | a softplus of their states | the benchmark demands it, and the state-space model has it too |

Windows and time are measured by the length of an event, which has 601 samples here and had
301 in the reactor study. An event lasts 30 units of time, and the windows are 0.5, 1 and 2
units long in both, that is 10, 20 and 40 samples here. The threshold depends on the unit.

| Invented system | Autoencoder as in the reactor study | Autoencoder here | Latent ODE, 2,000 steps | Latent ODE, 6,000 steps |
|---|---|---|---|---|
| hardening spring, velocity hidden | 0.0037 | 0.0007 | 0.12 | 0.0079 |
| store with a hidden buffer | 0.080 | 0.0019 | 0.0037 | 0.0011 |
| algebraic output with a hidden integrator | 0.63 | 0.046 | 0.047 | 0.047 |
| one transient that uses up a hidden source | 0.89 | 0.13 | 0.0028 | 0.0021 |
| two competing outputs with hidden brakes | 0.0078 | 0.0019 | 0.0021 | 0.0006 |

*Mean normalized squared error of free forecasts of four held-out events, which also chose the
model, after fitting 12 events. One seed. Autoencoder: the best of the 9 models of the reactor
study, with their windows of 5, 10 and 20 samples, and the best of the 27 here. Latent ODE:
four hidden states.*

- A search trains 27 autoencoders (three numbers of coordinates, windows and thresholds) or
  three latent ODEs (2, 4 and 8 hidden states), one after the other. Each is judged by free
  forecasts of the four held-out events with the solver of a study, and the best one is kept.
  The seed sets the first weights and the order of the samples.
- Two outputs have a window each, and the number of coordinates grows by one.
- Before an event, outputs and inputs are taken to be at rest at their first values.
- Nothing keeps a forecast of the autoencoder positive, as with SINDy and PySR.
- **Training is compiled with JAX.** The reactor study used PyTorch, where every small
  operation goes through Python. From the same weights both give the same losses and weights
  to 14 digits, and a test holds the numbers of the PyTorch code. In the trials a search of
  the autoencoder took 29 to 45 minutes of one Jetstream2 processor and one of the latent ODE
  about 53. The common budget is 65, so both budgets should hold the same models. If a search
  takes longer, only the models that were judged in time count at the common budget.
- A forecast needs numpy and scipy only.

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

Every worker owns one processor and takes the kinds of work it is told to take, in that order:
`programs` (LLM-SR's program form), `expressions` (its expression form), `short` (all others).
LLM-SR stops an evaluation after 30 seconds of wall time in both forms. So a search of programs
has its processor alone, at most four searches of expressions share one, and LLM-ODE only gets
the time that is left. The runner refuses anything else since 31 December, and the [reason is
below](#expression-searches-that-shared-a-processor). Limits on rollouts count processor time
and do not depend on what else a processor does. The launcher refuses to start if a kind of
work has no worker, if the disk has less than 7 GB per run, or if another run uses one of the
processors. Repeating the launch continues an interrupted run. `run_expansion_baselines.sh
--stop NAME` stops a run; LLM-SR and LLM-ODE cannot resume, so their unfinished searches start
again afterwards.

`check` runs every final model on the four held-out training runs and compares the error
with the one that its campaign wrote down. LLM-SR's campaign rolls out its best program of
all, so there is nothing to compare if that one was passed over.

`stops` looks for evaluations of LLM-SR that took 30 seconds of wall time with less than 25 on
the processor and got no score. It fits them again and says how many would have had one. In
the searches that count this has to be none. It uses the dates of the sample files, so a search
has to be copied with its dates.

## The full runs

| Language model | Run | Start (UTC), commit | Server | Workers |
|---|---|---|---|---|
| gpt-oss-120b, also SINDy and PySR | `expansion-baselines-v1` | 28 December, 19:32, `2ad2eed1` | first | `0-12:programs,short 13x15:expressions 14-15x3:short,expressions` |
| Gemma 4 31B | `expansion-baselines-v1-gemma-4-31b-it` | 29 December, 02:28, `04980383` | second | `9-14:programs,short 15x6:expressions,short 15x3:short,expressions` |
| Qwen4-35B-A3B | `expansion-baselines-v1-qwen4-35b-a3b` | 29 December, 02:27, `04980383` | second | `0-7:programs,short 8x6:expressions,short 8x2:short,expressions` |
| none, the two methods with hidden states | `expansion-baselines-v1-hidden` | 1 January, 11:19, `01ccb42b` | first | `0-12:short 15:short` |

Both servers are m3.large instances of Jetstream2 with 16 processors of the same type (AMD
EPYC-Milan) and the same package versions. The second one was built from the list of versions
that the first one had recorded (`setup_freeze.txt`). Its staged inputs have the same digest,
and it does the reference job in 49.7 s idle and in 49.3 to 50.6 s on all processors at once
(the first: 50.5 s, and 50.0 to 50.9 s). So both use the same limit of 65.3 minutes. A run
starts with, for example,

```bash
bash scripts/jetstream/run_expansion_baselines.sh expansion-baselines-v1 configs/expansion_baselines/full 0-12:programs,short 13x15:expressions 14-15x3:short,expressions
```

The run of the two methods with hidden states began while the other runs used the same
processors. So it was started by hand in a scheduling class that only gets time which nothing
else needs (`sudo systemd-run --scope --slice=user-1001.slice --uid=exouser --gid=exouser -p
CPUWeight=idle`). In a test a normal process beside it got 99.5 % of the processor. Its
searches count processor time, so they do not depend on what they get. On a free server the
launcher starts it as well, with `configs/expansion_baselines/hidden 0-15:short`. JAX has a
folder of its own, because the other runs use the environment:

```bash
uv pip install --python ~/af/venv/bin/python --target ~/af/site-jax-0.12.1 --no-deps jax==0.12.1 jaxlib==0.12.1 ml-dtypes==0.7.0 opt-einsum==3.4.0
```

A run writes models as soon as a search ends, with the code of its start. Those are interim
models. The code of the first run does not even know the rule for LLM-SR yet. **The final
models come from one later commit**, for all methods and all runs at once, into the folders
`models-final`, and the digests of those lists are the ones to publish.

### Expression searches that shared a processor

LLM-SR stops every evaluation after 30 seconds of wall time, in both forms. **For programs this
worked as published:** each search has its own processor, and every program that was stopped
had got at least 26.9 processor seconds, nine in ten of them all 30. **For expressions it did
not, and that was our fault.** Up to 15 of these searches shared one processor, some of them
also with LLM-ODE, whose searches use 12 processes each. So some evaluations were stopped after
a few processor seconds, half of them after less than 2.5. We found this on 31 December from
the time logs.

Every evaluation that may have been stopped too early was fitted again with LLM-SR's own
evaluator and enough time. The longest took 24.1 processor seconds. As a check, 320 evaluations
that had a score were fitted again as well, and every score was the recorded one.

| Language model | Searches that lost evaluations with a score | Lost, of all evaluations | Most in one search |
|---|---|---|---|
| gpt-oss-120b | 12 of 30 | 82 of 300,030 (0.03 %) | 23 of 10,000 |
| Gemma 4 31B | 14 of the 29 begun | 432 of 269,533 (0.16 %) | 228 of 10,000 |
| Qwen4-35B-A3B | 14 of the 21 begun | 535 of 184,625 (0.29 %) | 206 of 10,000 |

The slow expressions are often the better ones. Two of the lost ones would have been chosen in
the end, both with Qwen4 and seed 0: one for ADP with a training error 6 % lower, and one for
the photon number with the same error as the one that was chosen.

- **Since 31 December, 14:07 UTC, LLM-ODE only gets time that nothing else needs** (the
  scheduling class for idle time), on processors without a program search. An evaluation now
  takes 1.2 to 1.4 times its processor seconds, not 6 to 15 times, and none has been stopped
  early since. What LLM-ODE computes and what it is charged with do not change.
- **Rule, written down before the first repeat: every expression search that lost at least one
  evaluation with a score runs once more from the start, and the new search counts, whatever it
  finds.** The old searches are kept beside it.
- These are, with the number of the search in its plan and the evaluations lost:
  - gpt-oss-120b: nutrient 9 (23) and 10 (6), X 13 (21), 12 (14) and 14 (1), iodide 3 (5),
    voltage 6 (4), 7 (2) and 8 (1), photon number 15 (2), kinase activity 24 (2), ADP 0 (1);
  - Gemma: iodide 4 (228), 5 (87) and 3 (24), ADP 1 (21), 0 (17) and 2 (5), nutrient 10 (18),
    11 (5) and 9 (4), photon number 16 (16), 17 (3) and 15 (1), left percept 18 (2) and 19 (1);
  - Qwen4: nutrient 9 (206) and 10 (19), iodide 4 (67) and 3 (66), ADP 0 (48) and 1 (4), X 12
    (35) and 13 (24), photon number 15 (24) and 16 (16), voltage 6 (13) and 7 (7), left percept
    19 (5), kinase activity 24 (1).
- The repeats run on the first server from the same commits and plans, 13 at a time on two
  processors that nothing else uses. There an evaluation takes 1.06 times its processor
  seconds. In the end the command `stops` checks every search that counts.
- Nothing else was lost: of 360 other evaluations without a score, drawn at random from both
  forms and all three models, none got one in a second fit. In the older runs of the expression
  form (Phase C, its CSTR case and the noise study) no evaluation was stopped by the clock.

### The pace of Qwen4, and its helpers

The runs with a language model wait for the service most of the time. It takes every request
for gpt-oss-120b and Gemma 4, but not for Qwen4. On 29 December it refused about one request in
five with status 429, although the run kept to eight at once. A refused request only costs
time, because it is sent again. On 31 December it refused 1 to 5 %. With 19 places for requests
on both servers it answered a third more and refused a quarter. All users of the model share
what it can take, so a script now sets the number of places every ten minutes by the share that
was refused: 8 to 12 for the run, and fewer for its helpers below.

- **A second runner joins the run as soon as the one with Gemma has ended.** It has the same
  checkout, commit and plans, and takes LLM-SR's programs only, on processors 9 to 14, still
  one search per processor. Both runners share the locks of the searches and the places for
  requests.
- **Eight searches of LLM-SR's programs run on the first server** since 1 January, 12:10 UTC:
  numbers 8, 11, 14, 17, 20 (both outputs), 23 and 26. With Qwen4 such a search takes 40 to 66
  hours, because one evaluation needs 6 to 17 processor seconds. On the second server alone the
  last one would have ended about 6 January, after the maintenance of the service. Each begins
  as soon as the first run has freed a processor. Only the run of the class that gives way may
  use the same one. Commit, plan and limits are the same.
- **Two searches of LLM-ODE run on the first server** (published prompt, left and right
  percept, seeds 1 and 2, numbers 19 and 20). The one with seed 0 took more and more time, up
  to 35 processor minutes per iteration, and had done 87 of 200 after 34 hours. The published
  code spreads this work over 12 processes. On one shared processor the three would probably
  have lasted beyond 5 January.

The first server has the same commit, and its plans have the same digests. The results of both
groups are copied to the run when they are ready.

A search that one runner does is refused to the other before it touches anything. After five
tries the other one calls it LOST in its own log, which says nothing about the search. So when
all have ended, the start command is repeated once, and `status` has to count every search as
done.

The service is closed on 5 January from 7:00 to 19:00 Eastern Time. The searches wait up to a
week for it and then go on. The two servers are not affected.
