#!/usr/bin/env bash
# Replay the development panel. The ordinary user interface is discover, in scripts/run_experiment.py.
set -euo pipefail
usage() {
    printf '%s\n' 'Usage: bash scripts/mechanism_integration/reproduce.sh OUTPUT_NAME [WORKERS]' \
        'Run at the repository root. A new name starts a fresh run under output/.' \
        'Reuse that name to check receipts and continue after interruption.' \
        'See docs/PHASE_C_DISCOVERY_INTERFACE.md for required public inputs and evaluator releases.'
}
if [[ ${1:-} = --help ]]; then usage; exit 0; fi
if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ || ! ${2:-2} =~ ^[1-9][0-9]*$ ]]; then
    usage >&2
    exit 2
fi
dest="$PWD/output/$1"
workers=${2:-2}
release2=${AF_EXPANSION_22:-../autoformalism-benchmark-expansion-v2.2}
release3=${AF_EXPANSION_23:-../autoformalism-benchmark-expansion-v2.3}
public="$PWD/output/independent-verifier-20261227"
reading="$PWD/output/orion-flow-language-20261227"
answers="$PWD/output/feedback-paths-20261226"
pilot="$PWD/output/orion-expansion-pilot-20261226"
score="$PWD/scripts/joint_construction/validation_packet.py"
parity="$PWD/scripts/verification_feedback/parity.py"
for input in "$public/packets" "$reading/programs.json" "$answers/proposals.json" \
    "$pilot/intake.json" "$release2/src" "$release3/src" "$score" "$parity"; do
    if [[ ! -e $input ]]; then printf 'Missing %s\n' "$input" >&2; exit 2; fi
done
if [[ -L $dest || -L $dest/.development-replay || -L output ]]; then
    printf '%s\n' 'Choose a regular replay directory.' >&2
    exit 2
fi
if [[ ! -e $dest ]]; then
    mkdir "$dest"
    printf '%s\n' 'discovery-v1' > "$dest/.development-replay"
fi
if [[ ! -f $dest/.development-replay || $(cat "$dest/.development-replay") != discovery-v1 ]]; then
    printf '%s\n' 'Choose a new destination or a previous development replay.' >&2
    exit 2
fi

export PYTHONPATH="$PWD/src:$PWD" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$dest/plot-cache" XDG_CACHE_HOME="$dest/cache"
py=$(command -v python)
if [[ $py != /* ]]; then printf '%s\n' 'Activate the project Python environment.' >&2; exit 2; fi
study_module() {
    local task=$1
    shift
    "$py" -u -B -m "scripts.mechanism_integration.$task" "$@"
}
checked() {
    printf '\nRunning %s and checking its replay\n' "$1"
    study_module "$@"
    study_module "$@" --verify
}
seal() {
    "$py" -B - "$1" <<'PY'
import sys
from pathlib import Path
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
path = Path(sys.argv[1])
digest = read_json(path)[ids.DIGEST]
ids.read(path, digest)
print(digest)
PY
}
evaluate_panel() {
    local folder="$1/development" command=$2 lock requests responses scored
    lock=$(seal "$folder/lock.json")
    (cd "$release2"; PYTHONPATH="$PWD/src:$PWD" "$py" -B "$score" requests "$folder" "$pilot" "$lock")
    requests=$(seal "$folder/requests/manifest.json")
    study_module "$command" predict "$dest" "$lock" "$requests"
    study_module "$command" predict "$dest" "$lock" "$requests" --reverse
    responses=$(seal "$folder/predictions/manifest.json")
    (
        cd "$release2"
        export PYTHONPATH="$PWD/src:$PWD"
        args=(score "$folder" "$pilot" "$lock" --requests "$requests" --predictions "$responses")
        "$py" -B "$score" "${args[@]}"
        "$py" -B "$score" "${args[@]}" --replay
    )
    scored=$(seal "$folder/scores/manifest.json")
    (cd "$release3"; PYTHONPATH="$PWD/src:$PWD" "$py" -B "$parity" "$folder" "$pilot" "$lock" "$scored")
}

# The source directory of each fit contains four public files and a separate cited request.
checked prepare "$dest/entry" "$public" "$reading" "$answers"
invitations=$(seal "$dest/entry/manifest.json")
checked pools "$dest/entry" "$invitations" "$dest/training" --workers "$workers"
training=$(seal "$dest/training/lock.json")
checked extend "$dest" "$training" --workers "$workers"
checked specificity "$dest" "$training"
extended=$(seal "$dest/allocation/lock.json")
extra=$(seal "$dest/specificity/lock.json")

# Seal decisions before the release supplies schedules. Score only sealed predictions.
study_module registry freeze "$dest" "$training" "$pilot"
primary=$(seal "$dest/development/lock.json")
study_module reverse "$dest" "$primary" "$pilot"
study_module allocation_forecast freeze "$dest" "$extended" "$primary"
study_module allocation_forecast freeze "$dest" "$extended" "$primary" --reverse
study_module specificity_forecast freeze "$dest" "$extra" "$primary"
study_module specificity_forecast freeze "$dest" "$extra" "$primary" --reverse
evaluate_panel "$dest" registry
evaluate_panel "$dest/allocation" allocation_forecast
evaluate_panel "$dest/specificity" specificity_forecast
scores=$(seal "$dest/development/parity.json")
other=$(seal "$dest/allocation/development/parity.json")
checked allocation_review "$dest" "$scores" "$other"
comparison=$(seal "$dest/specificity/development/parity.json")
checked specificity_review "$dest" "$scores" "$comparison"

# The design calculation reads the sealed interpretations only. The evaluation reads the sensors.
checked grounding "$dest" "$training" "$public" "$reading"
sensors=$(seal "$dest/physical/manifest.json")
explanations=$(seal "$dest/physical/interpretations.json")
checked probes "$dest" "$explanations"
designs=$(seal "$dest/measurements/designs.json")
checked probes "$dest" "$designs" --sensors "$sensors"
checked orders "$dest" "$sensors"
orders=$(seal "$dest/physical/orders.json")
checked units "$dest" "$orders"
checked twins "$dest/controls"
outcomes=$(seal "$dest/measurements/outcomes.json")
twins=$(seal "$dest/controls/twins.json")
"$py" -B - "$dest/commitments.json" "$training" "$scores" "$orders" "$outcomes" "$twins" <<'PY'
import json, sys
from pathlib import Path
from scripts.verification_feedback.portable import store
commitments = dict(zip(("training","parity","orders","outcomes","twins"), sys.argv[2:], strict=True))
store(Path(sys.argv[1]), (json.dumps(commitments, indent=2) + "\n").encode(), False)
PY
checked atlas "$dest" "$dest/commitments.json"
study_module report "$dest" "$(seal "$dest/review/panel/atlas.json")" \
    --units "$(seal "$dest/unit_audit/manifest.json")" \
    --allocations "$(seal "$dest/allocation/results.json")" \
    --specificity "$(seal "$dest/specificity/results.json")"
checked anonymity "$dest" "$training" --workers "$workers"
printf 'Report and checked decisions in %s\n' "$dest"
