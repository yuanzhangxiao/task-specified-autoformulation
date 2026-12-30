# Running a protected search for functions

[Registered design](PHASE_C_PROTECTED_FUNCTIONS_PLAN.md) · [Single-problem interface](../scripts/protected_functions/single.py) · [Study interface](../scripts/protected_functions/study.py)

## One public problem

The initial model suggestions, fitted equations and deterministic graph
revision come first. The application then fits the full existing
function library. An additional language request, if justified, describes
a **function of an argument**. The numerical program proposes argument
bindings, checks admissibility, fits the gain jointly with the other
coefficients, and compares with the completed library winner. The winner
remains eligible even if every extra trial fails. An equation with a
smaller fitting error can still do worse on future inputs.

Use a [public training packet and cited reading](PHASE_C_DISCOVERY_INTERFACE.md)
with an empty sketch list. Work from the checkout root. Give each problem,
model profile, repetition and mode a fresh output directory. Omit all
held measurements. Keep the printed digests separately. The offline
commands below use externally supplied file and digest variables.

```bash
export PYTHONPATH="$PWD:$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="$PWD/.venv/bin/python"
B="$WORK/graph"
L="$WORK/library"
X="$WORK/protected"

"$PY" scripts/run_experiment.py discover fit "$PACKET" "$READING" "$B" \
  --order static --model gpt-oss-120b --repetition 0
```

On `awaiting_responses`, use the [standard collector](PHASE_C_DISCOVERY_LLM.md)
with the returned plan and digest. Repeat the command with
`--reply "$RESPONSES" "$REPLY_PIN"`. The initial plan contains four draws.
Use the final `artifact_sha256` as `BASE_PIN`. The next command takes
no language responses and returns `LIBRARY_PIN`.

```bash
"$PY" scripts/run_experiment.py discover expand "$PACKET" "$READING" \
  "$B" "$BASE_PIN" "$L" --mode library

"$PY" -m scripts.protected_functions.single continue \
  "$PACKET" "$READING" "$B" "$L" "$LIBRARY_PIN" "$X" --mode protected
```

A function turn is a new, post-fit question. If the last command pauses,
repeat it with the function response using the same two-argument
`--reply` option. If it finishes directly, skip collection. Keep the
original profile and the same output path through a pause. Rerun the
completed command with `--verify` and without `--reply`. That replay
checks the construction, library and saved attempts. Pass its final
`artifact_sha256` as `MODEL_PIN`. The new `interpretation.json` describes
the fitted equations and the limits of the formal reading.

```bash
"$PY" -m scripts.protected_functions.single forecast "$PACKET" \
  "$X" "$MODEL_PIN" "$SCHEDULES" "$OUT"
"$PY" -m scripts.protected_functions.single forecast "$PACKET" \
  "$X" "$MODEL_PIN" "$SCHEDULES" "$OUT" --verify
```

Here `SCHEDULES` is the ordinary discover forecast input with `packet`
and `batch` fields, including exact starts and no later targets.
Verification reverses the order of schedule evaluation. No collector
runs at forecast time. The results describe mathematical consistency
under the supplied reading. Physical identity of a latent state remains
open.

### Choose one mode before a run

| Mode | Eligible ordinary request | Eligible broader request | Other intervention |
| --- | --- | --- | --- |
| `reserve` | Extra library starts | None | None |
| `protected` | Language and library | None | None |
| `wide_library` | Extra library starts | Extra library starts | None |
| `wide_llm` | Language and library | Language and library | None |
| `restart` | Language and library | As in wide_llm unless redirected | Redirect diagnosed declines to a coefficient restart |
| `routed` | Language and library | As in wide_llm unless redirected | As in restart, with a deterministic graph edit for a missing route |

This command runs only the chosen mode. For a hybrid parent the
language profile is inherited. An algorithm-only parent requires a
`--model` for a language turn. `protected` is the default of this
**separate** command. None of the older discovery commands or defaults
change. In particular there is no LLM graph-revision flag in this
protocol. At most three starts follow the complete library search.
Missing or invalid expressions spend the request and leave room for
deterministic starts. No rule uses a system name, family identifier,
ranking by future errors or a specific driver name.

## Replaying a comparison

Use the identical worker settings, request journals and response files
for exact replay. Sampled responses cannot be reproduced from a seed
alone. Per the [previous replay guide](PHASE_C_SCRATCH_TRANSFER_REPLAY.md),
set `P` to the public panel, `R` to the base checkpoint root and `W`
to the worker count, at most six. Run the registry and the two stages of
`scratch_transfer.study` including verification. **Stop at its training
lock**. The earlier panel already has this lock. Set `ORIGINAL_PIN` to its
artifact digest and `X` to a separate extension root.

```bash
"$PY" -m scripts.protected_functions.study prepare "$P" "$R" "$X" \
  "$ORIGINAL_PIN" --workers "$W"
"$PY" -m scripts.protected_functions.study prepare "$P" "$R" "$X" \
  "$ORIGINAL_PIN" --workers "$W" --verify
```

The printed `prepared` digest is `PLAN`. A nonempty `batch` goes to
the [same batch collector](PHASE_C_MATCHED_FUNCTION_METHOD.md) as the
original requests. Its folder here is `$X/transfers/extra`. Transfer
only the sealed plans and the bundle. Copy back the worker's complete
`cache/` journals and `received.json` and set `WORKER_PIN` to the
returned bundle receipt digest. Never retry on quality. Omit the
`--worker-pin` option if no new questions were asked. While collection
is in progress, `finish --ready-only` may process completed packets.
This cannot produce a verified experiment.

```bash
"$PY" -m scripts.protected_functions.study finish "$P" "$R" "$X" "$PLAN" \
  --workers "$W" --worker-pin "$WORKER_PIN"
"$PY" -m scripts.protected_functions.study finish "$P" "$R" "$X" "$PLAN" \
  --workers "$W" --worker-pin "$WORKER_PIN" --verify
"$PY" -m scripts.protected_functions.evidence "$P" "$R" "$X" "$TRAINING_PIN"
```

Use the verified `training` digest as `TRAINING_PIN`. The evidence
ledger separates total starts, calls, numerical audits and language
requests for a procedure from the shared physical work. Its `evidence`
digest binds the audit. Transfer the verified training lock and its raw
SHA-256 to the independent custodian before receiving the previously
committed schedules.

```bash
"$PY" -m scripts.protected_functions.issue "$P" "$R" "$X" \
  "$TRAINING_PIN" --workers "$W"
"$PY" -m scripts.protected_functions.issue "$P" "$R" "$X" \
  "$TRAINING_PIN" --workers "$W" --verify
```

In the retrospective replay, add `--previous-issue "$PREVIOUS_SHA"`
to both commands to enforce identical original forecast records. Never
use that option to introduce a previous assignment on new problems.
Transfer the final `issued/lock.json` and its raw SHA-256 to the custodian.
Only after release of the reference trajectories, run

```bash
"$PY" -m scripts.protected_functions.recount "$P" "$X" "$EVIDENCE_PIN" \
  "$ISSUED_SHA" "$P/reference.json" "$REFERENCE_SHA"
```

Scoring checks exact event and target coverage, training variances,
initial conditions, sampled domains, committed identities, finite values,
fallback records and unchanged decisions. The comparison uses one
score per system after averaging repetition **errors**. The resampling
unit is the paired family. The retrospective and prospective studies
have separate denominators, reports and decision histories. No generated
packets, hosted responses or answers are in Git.
