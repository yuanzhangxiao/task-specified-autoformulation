# External baselines on the benchmark expansion

27 December 2026 · **Plans proposed, not frozen. No full run has started.**

Nine external baselines run on the nine clean, named, hard packets of benchmark expansion
v2.4. This page says what each method gets, what it may use, how its model is read at two
budgets and how it answers a study. The searches read training events only.

## Methods and settings

Every setting of a search is the one of the frozen plan that the method had in Phase B or
C. A test compares each plan with its source (`tests/test_expansion_baselines.py`).

| Method | Published search, kept | What differs from the publication |
|---|---|---|
| `sindy` | thresholds are always tuned | 12 thresholds; library of constant, linear, pairwise products, tanh |
| `spec_sindy` | our own variant | one model request adds up to 8 library terms; it is repeated at most twice if the reply cannot be read |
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

## Two budgets from one run

Every search runs to its published end and writes down its processor time after each
finished piece of work: a threshold, a generation, an iteration, a sample.

- **`published`**: the method's own choice at the end.
- **`common`**: the choice that the same search would have made with 25 processor minutes
  per packet. The log is read up to the last piece of work that ended inside the budget. The
  step that turns the search into a model has to fit in as well: LLM-ODE's comparison of
  whole systems, LLM-SR's fit of the chosen program. Nothing else changes.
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
- While SINDy, PySR and LLM-SR choose a model, a rollout of more than 60 seconds has failed;
  for LLM-ODE it is 30 seconds. SINDy and PySR had no such limit before, and one stiff
  model could use up the whole run.
- A program of LLM-SR that reads later rows of the data is a failure of the method, as
  decided in Phase C.
- An outage of the service is waited out for six hours and the search is then repeated. An
  error of the program around a method stops the reading. Neither is booked as a failure of
  the method.

## Forecasts

`freeze` writes one sealed file per model and a list of all digests, for publication before
the schedules are locked. `forecast` reads these files and the handout of a study and
writes files in the submission format of the benchmark. An entry is a method with a seed
and a budget, such as `pysr.s1.common`.

- Equations are solved with linear inputs between the knots at a relative accuracy of 1e-9,
  by RK45 and, if that fails, by Radau.
- D3's and HDTwinGen's changes are added from sample to sample, as they were fitted.
- **A program of LLM-SR that reads the rows so far runs as it is, along the grid of its
  training runs.** In Phase C such programs were rewritten by hand as differential
  equations. Here nobody rewrites a model. If a program needs the present row only, it is
  solved like an equation.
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
may share a processor. Repeating the launch continues an interrupted run.
