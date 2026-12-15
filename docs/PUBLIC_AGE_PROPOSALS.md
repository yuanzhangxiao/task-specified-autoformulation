# Can a proposer build an age model without a supplied equation?

14 December 2026 · [Local report](../output/incidence-public-20261214/REPORT.html)

## Question and information boundary

Can the current 20B proposer generate a small ODE from scientific prose and a grouped incidence table? The analyst had seen the reference equations and the full table. The experiment withholds those equations, earlier model libraries, fits, plots and older counts from fresh model calls. It cannot undo knowledge acquired in the earlier study. This is a retrospective development experiment. No claim of independent biological discovery follows from fitting these data.

The older field interpreters expect channel relationships in the task. The command probes them against each text and the incidence target. Grouped counts require a different observation interface from point observations of trajectories. This experiment combines scientific interpretation and construction in one structured call, then applies the project's restricted parser, dependency checks, numerical engine and grouped-count likelihood. This path does not require an author to transcribe equations from a response.

## Inputs

The account owner provided a table derived from [IARC CI5plus](https://ci5.iarc.who.int/ci5plus/), Ferlay J, Colombet M and Bray F, IARC CancerBase No. 9, Lyon, 2024 summary extract v1.1. It pools both sexes across 15 European registries, 2008–2017, for all cancers excluding C44. The source member is `outputs/modeling_incidence_life_span/data/ci5_pooled_all_cancers.tsv` in the collaborator's archive. The run used a local reconstruction from the earlier verbatim table. Its bytes match the previously recorded SHA-256 `8e0dc62eff858c71f821afebeeb2e68066f8797bafd8c6ffbd5654b52598747f`. No other archive file or prior fit is needed.

Each public request begins with the following text.

> Construct a mechanistic dynamical model explaining the age-dependent incidence of cancer. Consider the accumulation of molecular damage, the emergence of cancer precursors, and age-dependent changes in the tissue environment. Explain both the rapid increase in incidence during adulthood and its slowdown at advanced ages.

A second arm removes only the middle sentence. Both prompts mention slowing with age. No conclusion about spontaneously discovering that qualitative fact is justified. The same eight rows of cases, person-years and rates for ages 25–64 follow. Grouping and model restrictions appear in the system instruction. Each request starts without conversation history. Inspect the full messages and schema in the prepared manifest.

## Protocol

* The project transport uses the pinned GPT-OSS-20B revision on ACES. The two arms get the same 12 seeds (100–111), temperature 0.8, up to 3,584 tokens per answer. One sealed request and receipt per label. The server receives only the worker files and request manifest. The separate local design record holds the data hash and evaluation choices.
* The proposer chooses one to three nonnegative hidden states and their initial values, derivatives and rate readout. Time runs from birth in centuries. The constructor supplies restricted arithmetic and elementary functions. There are at most four distinct positive coefficient names in [0.001, 50] plus the overall rate multiplier. Numeric literals in expressions are fixed by the proposer. The name limit does not count these literals. State names carry no preassigned scientific meaning.
* The runtime extracts dependencies and rejects unknown symbols, disconnected states, unsupported expressions and invalid numerics. It normalizes matching derivative labels, explicit current-time notation, and common operator spelling. No alternative model replaces a failed draw. Nonnegativity is checked on a grid, not proven continuously. Integrate a separate auxiliary variable with derivative equal to the predicted rate shape. Its increments divided by 0.05 give bin averages under uniform person-time within each bin.
* For each proposal, estimate the positive scale from total counts conditional on its shape. Optimize remaining coefficients with the same eight deterministic log-space starts and up to 300 evaluations per start if any free coefficients are present. Use signed square roots of the Poisson deviance as residuals. Fitted paths and age extrapolations must agree under step refinement. The optimum is local.
* Select one model per arm by minimum Poisson deviance over ages 65–74, breaking ties by label. Save the selection, refit only selected structures through age 74 and save their forecasts before evaluating 75–84. An arm without a valid candidate abstains. The open-ended group at 85+ is excluded. These are different age strata of a pooled population. They do not trace a cohort or patients over time.

## Reproduction

Use the project environment with CasADi and jsonschema. The launch command submits a paid cluster job only when there is no existing intent for that manifest. Skip submission for offline replay with the saved receipts.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=output/incidence-public-20261214
.venv/bin/python -m scripts.public_age_proposals "$r/counts.tsv" "$r/batch"
.venv/bin/python -m scripts.prompt_20b_transport submit --root "$r/batch"
.venv/bin/python -m scripts.prompt_20b_transport status --root "$r/batch"
# After completion
.venv/bin/python -m scripts.prompt_20b_transport fetch --root "$r/batch"
.venv/bin/python -m scripts.fit_public_age_proposals "$r/counts.tsv" "$r/batch" "$r/analysis"
.venv/bin/python -m pytest tests/test_public_age_ode.py tests/test_prompt_20b_transport.py
```

The recorded analysis is bound to data, answers, source hashes and dependency versions. Resume in the same directory. Use a new analysis path if the implementation changes. The public request digest was `358cc0b05627c4cf25283b3854fe3325a5b2cd1e6a0de0ec1bcb067d55bc099b`.
