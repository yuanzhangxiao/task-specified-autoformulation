# Reproducing the 24-fit comparison

See the [simulation registration](PHASE_C_FIT_ALLOCATION_PLAN.md),
[device registration](PHASE_C_FIT_ALLOCATION_TRANSFER.md),
[method and guarantees](PHASE_C_FIT_ALLOCATION_METHOD.md), and
[schedule exchange](PHASE_C_FIT_ALLOCATION_ROUTING.md).
The code runs independently of notebooks. The signed study records,
large arrays, provider journals and plots are local research artifacts.
The reproduction below needs the original journals. A new generation
campaign can yield different replies and timing records with the same seeds.

## Setup

Run from the project checkout using Bash. The original numerical environment
was arm64 macOS, Python 3.12.16, NumPy 2.3.5 and SciPy 1.16.3. The pinned
calibration refers to the exact earlier training records, including the
source and numerical environment. Replaying on a different platform may
require a new registration. Do not bypass a mismatched receipt.

```bash
set -euo pipefail
source .venv/bin/activate
export PYTHONPATH=src:. PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_DYNAMIC=FALSE
export MPLBACKEND=Agg
m=scripts.fit_allocation
a=output/transfer-hybrid-20261224
w=output/fit-allocation-20261224
mkdir -p "$w"
export MPLCONFIGDIR="$PWD/$w/mpl" XDG_CACHE_HOME="$PWD/$w/cache"
```

## Earlier training records

The [previous study](PHASE_C_TRANSFER_HYBRID_REPLAY.md) supplies
`$a`. Calibration needs the training samples, candidate receipts
and original decisions. It does not look at the previous study's
held-out measurements. Keep an excluded copy of the fitted policy for
each earlier system. All new systems use the full calibration.

```bash
python -m "$m.calibrate" "$a" "$w/calibration" --workers 5
python -m "$m.stopping" "$a" "$w/stop.json"
```

The following optional replay treats all earlier systems as development
data. It is separate from the prospective analysis.

```bash
d="$w/development"
python -m "$m.study" "$a" "$d" "$w/calibration" \
  5da0833e2b236e144d4b7eb425ad89a914e1cfad4f53d08ca3f50ff05cb89b0c \
  71ffbb57e639cb7f32aaea0b7ff099d0d462589da40973af416c0f0a656ca3fe --workers 5
prior=dba1f90e85c984dca0d4b78ed4e1fb56a9d6ab1ddb5806240ceacc6fdd10af89
python -m "$m.issue" "$a" "$d" "$prior"
python -m "$m.standalone" "$a" "$d" "$w/calibration" "$prior" --workers 5
python -m "$m.handoff" "$a" "$d" "$w/calibration" "$prior" --workers 5
python -m "$m.evaluate" "$a" "$d" 147d9ac7b539e0d2146e84a77621994d79a6ac3c5ceeaed0ea165f759b294cd0
measure=20f41d70f0452f71eba2c912d187e162ddb6357c7102bde3c02dc6168cf79fea
cold=9bfac021e9a7c9be02c7c4eae6921c97f96226d631e01344cb88b37b566e14ec
stop=ae43bbb8eb04b538d22df57bec23db8764ec7ebeb89f0a3cfb171e4478625159
python -m "$m.compare" "$w/past-summary.json" --panel "$a" "$d" "$measure" "$cold"
python -m "$m.switch_scores" "$w/past-switch.json" --panel "$a" "$d" "$measure" "$cold" "$stop"
python -m "$m.replicate" "$w" "$w/past-verification.json" --earlier "$a"
python -m "$m.late" "$w" "$prior" --earlier "$a" --workers 5
python -m "$m.late_scores" "$w" 2e91dddaedc6eff78d6ed5a43c5ab025f74765f230ce70aeb9f7312d05f4b2e0 --earlier "$a"
python -m "$m.display" "$w" "$w/earlier-replay" --earlier "$a" \
  --same-parent 60f38494186d7ba5c92144d1aede4c4552ba14e22cbcf26488ebdef1bc8fef7a
```

## New panels and inference boundary

```bash
python -m "$m.panel" "$w"
python -m "$m.measured" "$w"
```

Add `--download` to the second command if the seven pinned data
archives are absent. Source attribution and split definitions appear
in the [measurement registration](PHASE_C_FIT_ALLOCATION_TRANSFER.md).
Ground-truth labels are used for grouping and display after predictions
have been committed. The public description of each measured device
goes to Qwen. Numerical search sees scaled inputs, training outputs,
the structured nominations, and optional approved expressions.

Each of `set-a`, `set-b` and `equipment` has two `jobs/states-*`
directories and two `bridge/forms-*` directories. Only the generated
request packages, their worker code and checksums go to inference.
The cluster layout places these directly under `states/` and
`forms/` in each batch. The state runner takes its absolute job
directory as argument. The corresponding forms runner is conditional
on that job succeeding. It reconstructs the family request by copying
only driver, mode, sign and doubling fields into the fixed template.
For the seven-device batch we reused the same server process across
both stages and seeds. The request content and the worker are unchanged.
No output-dependent retries are allowed. Each call creates a reservation
and a journal response. Review unfinished reservations explicitly before
recovery. Never silently repay a reservation.

An original return archive has exactly eight regular files. From the
remote batch directory they can be packed with the following command.

```bash
test -n "$batch"
tar -czf - states/states-{617,829}/{plan.json,calls.jsonl} \
  forms/forms-{617,829}/{plan.json,calls.jsonl} > ../"$batch".tar.gz
```

The local reader verifies the exact requested inventory, file types,
sizes, plans, responses, usage and complete set of ordered requests.
Every second-stage plan is recomputed from the locally validated state
response. Only verified journals are installed. Both inference and
numerical replay reuse existing immutable checkpoints.

## Lock every forecast

For each returned batch put the archive at `$w/$batch.tar.gz`.
The following commands use `jq` to collect the checksums. Check
them against the published commitments for an exact replay. Without
the original journals the correct identities will differ.

```bash
pins=()
for batch in set-a set-b equipment; do
  python -m "$m.receive" "$w" "$batch" "$w/$batch.tar.gz"
  verified=$(jq -r .artifact_sha256 "$w/$batch/verified.json")
  python -m "$m.freeze" "$w" batch "$batch" "$verified" --workers 5
  pins+=(--panel "$batch" "$(jq -r .artifact_sha256 "$w/comparisons/$batch/lock.json")")
done
python -m "$m.freeze" "$w" seal "${pins[@]}"
lock=$(jq -r .artifact_sha256 "$w/trial-lock.json")
python -m "$m.routes" "$w" "$lock"
routes=$(jq -r .artifact_sha256 "$w/schedules.json")
python -m "$m.late" "$w" "$lock" --workers 5
final=$(jq -r .artifact_sha256 "$w/final-round.json")
printf '%s\n' "$lock" "$routes" "$final"
```

The batch command performs original searches, policy comparisons,
command-only forecasts, separate cold deployments and one-way switch
checks. The supplemental routes file commits all possible schedules of
the learned trees, including routes that the policy did not take.
Its checks use the same two archived prefixes. The
[same-parent control](PHASE_C_FIT_ALLOCATION_PARENT.md) reuses
those same proposals and changes only the final round of the ordinary
search. It locks both full-budget and exact-trial forecasts. None of
these commands needs the held-out response arrays. The `--redo` option
requires reproduced results to agree with the cached files.

## Score and audit

Commit all three external pins before scoring. The following commands
assume that `lock`, `routes` and `final` have already been compared
with the committed values.

```bash
python -m "$m.outcomes" "$w" "$lock"
summary=$(jq -r .artifact_sha256 "$w/outcomes.json")
python -m "$m.exchange" "$w" "$summary" "$routes"
exchange=$(jq -r .artifact_sha256 "$w/exchange.json")
python -m "$m.replicate" "$w" "$w/verification.json" --outcomes "$summary"
python -m "$m.late_scores" "$w" "$final" --outcomes "$summary"
late=$(jq -r .artifact_sha256 "$w/final-round-scores.json")
python -m "$m.display" "$w" "$w/report" --scores "$summary" --exchange "$exchange" --same-parent "$late"
python -m "$m.figure" "$w" "$exchange" "$w/report"
```

The independent ODE check uses a matrix exponential of the augmented
continuous system for each held input. It shares the restricted static
expression evaluator. It verifies per-record errors and reports the
maximum pointwise disagreement normalized by the larger of the training
standard deviation and the absolute original prediction. A trajectory
requiring a fallback cannot certify the equation and is counted separately.
The check changes no forecast or score.

The static figure in `allocation.svg` and `allocation.png` reads the frozen
LF policy, the counts of realized schedules and the paired estimates.
One square marks one distinct fit. The color identifies which search paid
for it. A guided fit may still be an ordinary numerical edit. The numbers
of runs include both seeds. The interval calculation groups the two seeds
within each system. The reassignment comparison isolates the benefit of
using feedback at the same overall mix of schedules.

The offline report includes the individual traces, equations, refitted
gains, decision evidence, and matched-trial sensitivity. The two CSV
files contain scores at system and record levels. `systems.csv`
gives the primary and trial-matched comparisons. `events.csv` uses
the full 24-fit budget and includes the single switch and shared-parent control. `model` indexes
a model within one output only. Neither file is input to search.

```bash
python -m pytest -q tests/test_fit_allocation*.py tests/test_transfer_hybrid*.py
ruff check scripts/fit_allocation tests/test_fit_allocation*.py
node scripts/fit_allocation/smoke.cjs "$w/report"
```

The optional last check uses Playwright Core and an offline Chrome
instance. Set `AF_CHROME` if the executable is outside the default
macOS location. A second argument names an optional screenshot directory.
