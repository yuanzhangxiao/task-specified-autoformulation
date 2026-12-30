# Replaying the matched transfer comparison

[Registration](PHASE_C_SCRATCH_TRANSFER_PLAN.md) · [Training runner](../scripts/scratch_transfer/study.py) · [Forecasting](../scripts/scratch_transfer/issue.py) · [Scoring](../scripts/scratch_transfer/recount.py)

The unit of discovery is one public problem. The unit of comparison
is one previously unseen system. A family is the resampling unit.
Run the code from the project root in the recorded Python environment.
The checked-in code contains no hosted responses or synthetic packets.
Reproducing *these draws* requires the original sealed caches. The
instructions for a new study apply only to a separate, unexamined panel.

## What goes where

| Artifact | Producer and boundary |
| --- | --- |
| `manifest.json`, `public/` | The custodian supplies a four-file public packet per system plus a public reading with an empty sketch list. Only the digest of each future input batch is available. |
| `enroll.json`, `transfers/initial/` | The registry verifies public bytes and both code versions. It derives every initial request from the original public sketch interface. |
| `fits/…/frozen/` | Original fit and static algorithmic graph revision. The four requests belong to that repetition. The algorithm-only job makes no requests. |
| `fits/…/library/`, `fits/…/successor/` | Two continuations from the exact same frozen result. Each solves the deterministic prefix. The successor can pause at its decision to request an operation. |
| `screen.json`, `transfers/function/` | The runner checks the two prefixes including training evidence, coefficient vectors and function gate. It collects only the requests that passed. |
| `training/ready.json`, `training/lock.json` | Full selection receipts. A reverse replay must match before the runner publishes the second file. |
| `held/` | The custodian releases the committed input-only schedules after the verified training lock. |
| `issued/submission.json`, `issued/lock.json` | One file of curves per system and label. Reversing batch and job order must reproduce the first submission before the plain transfer lock is published. |
| Released truth | The independent scorer takes custody of the single forecast lock before producing any reserved trajectory. |
| `analysis/training.json`, `analysis/recount.json` | Audits of receipt ancestry, actual effort, forecasts, scores and support. Only the second calculation requires reference outcomes. |

System names select directories. Neither the parent, the numerical
continuation nor the language request sees a family label, an answer key,
a future input or the scores of another fit. The ordinary public brief
does carry signal names, domains and the stated mechanisms. That matters
for interpreting a comparison of descriptions with and without LLM help.
The study does not test translation from unrestricted prose to a formal
reading.

## Reproduce the run

Use the [registered seals](PHASE_C_SCRATCH_TRANSFER_PLAN.md) and the
digests in the results note. Set the variables ending in `_PIN` from
those external records. Model, batch and receipt pins are artifact digests.
The manifest, public training release, forecast lock and reference file
also have raw SHA-256 digests. Supply each command the kind shown below.

```bash
export PYTHONPATH="$PWD:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PY="$PWD/.venv/bin/python"
P=output/astra-scratch-transfer-20261230
R=output/orion-scratch-transfer-20261230
W=6

"$PY" -m scripts.scratch_transfer.registry "$P" "$R" "$MANIFEST_SHA"
"$PY" -m scripts.scratch_transfer.study screen "$P" "$R" "$ENROLLMENT_PIN" \
  --workers "$W" --worker-pin "$INITIAL_RECEIVED_PIN"
```

The screen runner accepts `--ready-only` for incremental work while
the collector is active. That option never emits a complete screen. A
finished batch includes the original bundle, job files, timing receipts,
start and end journals, responses and `received.json`. Offline verification
rebuilds the receipt from every attempt. Installation, transmission,
service time and numerical optimization are different costs. Interrupted
work is marked in the local receipt.

```bash
"$PY" -m scripts.scratch_transfer.study finish "$P" "$R" "$SCREEN_PIN" \
  --workers "$W" --worker-pin "$FUNCTION_RECEIVED_PIN"
"$PY" -m scripts.scratch_transfer.study finish "$P" "$R" "$SCREEN_PIN" \
  --workers "$W" --worker-pin "$FUNCTION_RECEIVED_PIN" --verify
"$PY" -m scripts.scratch_transfer.evidence "$P" "$R" "$TRAINING_PIN"
```

If zero invitations are emitted, omit `--worker-pin` on both finish
commands. For a fresh run, send the raw and artifact digests of the
verified training lock to the custodian. Wait for the confirmed input
release before running the following commands.

```bash
"$PY" -m scripts.scratch_transfer.issue "$P" "$R" "$TRAINING_PIN" --workers "$W"
"$PY" -m scripts.scratch_transfer.issue "$P" "$R" "$TRAINING_PIN" --workers "$W" --verify
```

After releasing the final raw lock digest and receiving the independently
scored reference file, run

```bash
"$PY" -m scripts.scratch_transfer.recount "$P" "$R" "$EVIDENCE_PIN" \
  "$ISSUED_SHA" "$REFERENCE_FILE" "$REFERENCE_SHA"
```

The complete-case recount fails closed on absent forecasts, unmatched
factorial comparisons, lost targets or zero variance. A genuine failed
issuance must stay on the roster and be disclosed under the registered
failure protocol. It cannot authorize promotion. A valid recorded
persistence fallback stays in the loss and loses support for that slot.

## Collect fresh responses only for a new trial

From a new run directory, copy only the appropriate
`transfers/<stage>/{bundle.json,jobs/}` to an authorized Jetstream2
worker. Supply the exact files below from the registered checkout
with the same relative paths.

- `configs/discovery_language_models_v1.json`
- `scripts/discovery_llm/{__init__,protocol,collect}.py`
- `scripts/function_comparison/{__init__,batch}.py`

Run `python3 -B -u -m scripts.function_comparison.batch STAGE BUNDLE_PIN --live`
once per authorized stage. Run `initial` after enrollment and `function`
only after screening. Copy the sealed cache and `received.json` back to
their stage directory. Record the returned receipt digest independently.
The worker needs the prepared prompts and transport metadata only.
Use one worker, protect the journals, and preserve partial attempts on
interruption. Only explicit rate-limit refusals qualify for the registered
retry rule. No sampling for a more convenient answer.

## Interpreting the clocks

One hybrid graph fit is the common ancestor of three forecasts. Its
starts and objective evaluations count once in a comparison of physical
work and once per relevant policy in a comparison of per-policy budgets.
The two continuations execute the same deterministic prefix for an
explicit equality check. A delayed response resumes prior work through
its checkpoints. A count of calls is a count of objective evaluations,
not a count of independent hypotheses, accepted changes or simulated
ODE steps. Recorded work includes failed or displaced candidates.

Use the full per-system errors to see whether a gain survives removal
of one family. Never average predicted trajectories over repetitions,
choose the best sampling seed, or treat four paired schedules as four
new physical systems. Supporting a public predicate certifies only the
formal checks on a fitted representation. It does not establish a hidden
state's physical identity.

## Inspect all decisions and curves

After independently reconstructing the scores, run

```bash
"$PY" -m scripts.scratch_transfer.report "$P" "$R" "$RECOUNT_PIN" \
  "$REFERENCE_FILE" "$R/report"
```

Open `report/index.html` locally. Each system links to its own page of
observed curves, each policy's actual predictions, training decisions
and displayed equations. The figure lets the reader switch repetitions,
targets and visible methods. It never fits a model or averages curves.
All times and target values on the plots are in supplied units. The
equation display rounds coefficients and states the scaling used.
`systems.csv` and `target-errors.csv` carry numerical evidence for the
same linked systems. The isolated display contains no network requests.

## Pre-scoring identity check

On the original run the issuing wrapper compared two launch-specific
identifiers literally when the function gate was closed. All 528 forecast
files had been generated, but 40 of 120 no-invitation pairs failed that
additional check. In each pair the selected point differed only in its
top-level fit receipt. Consequently the two decision hashes, and the
two strings identifying the served model, differed even though the
predictions agreed.

Before modifying the checker we fixed the SHA-256 of the sorted
relative-path to raw-file-hash mapping, encoded as compact JSON, at
`6ce88e712cd432a8285d748c10d508c5f6124f3e3e43c9c2ba2a2e1e2038c9ef`
(`first-pass-raw.json`). All forecasts are checked against their original
individual hashes. The revised wrapper verifies each arm's own selected
and served IDs against its own committed model, including its receipt.
Only for the comparison across arms does it omit the top-level receipt
and the two validated identity strings. Every coefficient, equation,
curve, fallback, support flag, schedule and other field must match exactly
when the gate was closed. The correction changes no policy, fit, prediction
or score. There was only one release to the scorer.
