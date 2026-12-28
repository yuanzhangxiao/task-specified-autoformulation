# External baselines on the benchmark expansion

28 December 2026 · **Plans frozen on the project lead's word, before the first search of the
full run.** Orion can still object to a setting; only the searches it touches would be repeated.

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

- All methods with a language model use gpt-oss-120b on the Jetstream2 service instead of
  the models of their papers.
- PySR had 40 iterations in Phase B and C and returns to its default of 100.
- Three independent runs per method and packet. PySR, D3 and HDTwinGen take a seed. LLM-SR
  and LLM-ODE have none, so every run samples afresh. SINDy is deterministic and runs once.

## Data

- A packet holds 16 training events. A method that chooses among models by held-out error
  fits 12 of them and chooses on the other four, the same four for every such method.
- **The four were chosen from the public schedules alone, before any baseline ran.** They
  are one event of each kind (a pulse, a step, a periodic input or ramp, and an event with
  several changes), and all their command levels lie inside the range of the other twelve.
  The undisturbed run and all runs with a shifted start are fitted. The list is
  `configs/expansion_baseline_inputs_v1.json`.
- LLM-SR has no such step and fits all 16 events.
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
- LLM-SR is charged with all looks and with the fit of the program it keeps. The other fits
  repeat what the search was charged with, so they do not count twice.
- Every call of a program starts from its text, so nothing is carried from one call, or one
  forecast, to the next.
- The list of models says how many better programs were passed over, for which of the two
  reasons, and both scores.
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
  per packet. The log is read up to the latest piece of work that ended inside the budget
  together with the step that turns the search into a model: LLM-ODE's comparison of whole
  systems, LLM-SR's fit of the chosen program. That step is really done and timed for the
  moment in question. Nothing else changes.
- With two outputs, LLM-SR's two searches get half of the budget each.
- Waiting for the language model costs nothing. Requests and tokens are reported apart.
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

`freeze` writes one sealed file per model and a list of all digests, for publication before
the schedules are locked. `forecast` reads these files and the handout of a study and
writes files in the submission format of the benchmark. An entry is a method with a seed
and a budget, such as `pysr.s1.common`.

- Equations are solved with linear inputs between the knots at a relative accuracy of 1e-9,
  by RK45 and, if that fails, by Radau. An overflow inside an expression is infinite, as in
  the methods' own arithmetic, so `1 / (1 + exp(x))` is 0 for a large `x`.
- D3's and HDTwinGen's changes are added from sample to sample, as they were fitted.
- **A program of LLM-SR that reads the rows so far runs as it is, along the grid of its
  training runs**, on these rows and copies of the present one. In Phase C such programs
  were rewritten by hand as differential equations. Here nobody rewrites a model. If a
  program needs the present row only, it is solved like an equation. Because of its long
  table, a program along the grid may take 1,200 seconds.
- A rollout of more than 300 seconds or with a value that is not finite has failed. Nothing
  is clipped or replaced.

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
the disk has less than 7 GB, or if searches of an earlier launch still run. Repeating the
launch continues an interrupted run. `run_expansion_baselines.sh --stop NAME` stops a run;
LLM-SR and LLM-ODE cannot resume, so their unfinished searches start again afterwards.

`check` runs every final model on the four held-out training runs and compares the error
with the one that its campaign wrote down. LLM-SR's campaign rolls out its best program of
all, so there is nothing to compare if that one was passed over.

## The full run

It started on 28 December 2026 at 19:32 UTC on Jetstream2, as `expansion-baselines-v1` from
commit `2ad2eed1`, with

```bash
bash scripts/jetstream/run_expansion_baselines.sh expansion-baselines-v1 configs/expansion_baselines/full 0-12:programs,short 13x15:expressions 14-15x3:short,expressions
```

The run writes models as soon as a search ends, with the code of its start, which does not
yet know the rule for LLM-SR. Those are interim models. **The final models come from one
later commit**, for all methods at once, into the folder `models-final` of the run, and the
digests of that list are the ones to publish.
