#!/usr/bin/env bash
# Reproduce the released, already unblinded studies. No calls to an LLM or network.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: bash $0 OUTPUT_ROOT TRAINING_PACKETS LOCKED_METHOD_JSON [WORKERS]" >&2
    exit 2
fi
dest=$1
training=$2
method=$3
workers=${4:-2}
if [[ -z $dest || ! -d $training || ! -f $method || ! $workers =~ ^([1-9]|1[0-6])$ ]]; then
    echo 'Expected an output folder, existing inputs and 1 to 16 workers.' >&2
    exit 2
fi
export PYTHONPATH=src:. PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
reports=scripts.ordered_assessment
first="$dest/provider-1"
second="$dest/provider-2"
study="$dest/study"

study_receipt() {
    python -c 'import sys
from scripts.ordered_assessment.audit import receipts
x = receipts()
for k in sys.argv[1:]:
    x = x[k]
if not isinstance(x, str) or len(x) != 64:
    raise ValueError("Expected a registered digest")
print(x)' "$@"
}

blind_replay() {
    local key=$1 source=$2 evaluator=$3 folder=$4
    local protocol manifest issue submission
    protocol=$(study_receipt "$key" protocol)
    manifest=$(study_receipt "$key" manifest)
    issue=$(study_receipt "$key" issued)
    submission=$(study_receipt "$key" submission)
    python -m "$source.generate" prepare --root "$folder"
    python -m "$source.generate" release --root "$folder" --protocol "$protocol"
    local flags=(--folder "$folder" --protocol "$protocol" --manifest "$manifest"
                 --root "$study/$key" --workers "$workers")
    python -m "$reports.$evaluator" issue "${flags[@]}"
    python -m "$reports.$evaluator" assess "${flags[@]}" --issued "$issue"
    python -m "$source.score" --root "$folder" --protocol "$protocol" \
        --submission "$study/$key/submission.json" --sha256 "$submission"
}

python -m "$reports.design" --root "$study/design" --public "$training" \
    --method "$method" --expected "$(study_receipt method)"
blind_replay blind scripts.orion_assessment transfer "$first"
blind_replay exchange scripts.orion_exchange challenge "$second"
python -m "$reports.simulate" --root "$study/simulation" --workers "$workers"
python -m "$reports.stress" --root "$study/stress" --workers "$workers"
python -m "$reports.scale_study" --root "$study/prior"
flags=(--root "$study" --first "$first" --second "$second")
python -m "$reports.numerics" "${flags[@]}" --workers "$workers"
python -m "$reports.tabulate" "${flags[@]}" --out "$study/evidence"
python -m "$reports.report" --folder "$study/evidence" --out "$study/review/REPORT.html"
