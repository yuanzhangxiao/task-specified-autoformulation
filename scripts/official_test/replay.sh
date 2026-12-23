#!/usr/bin/env bash
# Verify the single registered publication. A missing release must never
# silently generate new test targets. Run from the checkout root.
set -euo pipefail
umask 077

if [[ $# -gt 1 || ! -x .venv/bin/python || ! -f scripts/official_test/study.py ]]; then
    echo 'From the checkout run bash scripts/official_test/replay.sh [test-root]' >&2
    exit 2
fi
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
work=${1:-output/formal-test-20261223}
dev=artifacts/phase-c-development-final-v2
train=output/formal-freeze-20261223/main
prev=output/formal-validation-20261223
public=output/connected-rehearsal-20261222/inputs
pub="$work/review"
delivery="$work/predictor"

pins=$(python - "$work" <<'PY'
from pathlib import Path
import sys
from scripts.formal_evaluation import identity
from scripts.official_test import equations, study
root = Path(sys.argv[1])
p = equations.registered()
if root.is_symlink() or not (root / "intake/commitments.json").is_file():
    raise SystemExit("Replay requires a completed test release")
identity.read(root / "intake/commitments.json", p["intake"])
print(p["method"], p["plan"], p["request"], p["predictions"], p["outcomes"],
      study.results()["summary"])
PY
)
read -r model intakeid req pred key scored <<< "$pins"

# Validate the closed reference inventory, including every development binding.
python -m scripts.official_test.custody prepare --method "$train/method" \
    --source data_raw --development "$dev" --expect-plan "$intakeid" --out "$work/intake"
python -m scripts.official_test.deploy --method "$train/method" --root "$work" \
    --requests "$work/intake/public/requests.json" --expect-requests "$req"

# Disable site startup, including editable project installs. Only the staged
# source, fitted rules and schedules are required by the forecasting process.
libdir=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
(
    cd "$delivery"
    export PYTHONPATH="src:.:$libdir"
    python -S -m scripts.formal_evaluation issue --method method --expect-method "$model" \
        --requests requests.json --expect-requests "$req" --out ../issued --workers 1
)

python -m scripts.official_test.equations --root "$work" --out "$work/equations" --workers 1
python -m scripts.formal_evaluation score --method "$work/method" --expect-method "$model" \
    --requests "$work/intake/public/requests.json" --expect-requests "$req" \
    --predictions "$work/issued/predictions.json" --expect-predictions "$pred" \
    --outcomes "$work/intake/private/outcomes.json" --expect-outcomes "$key" \
    --out "$work/results"
python -m scripts.official_test.audit --root "$work" --training "$public" \
    --expect-summary "$scored" --out "$work/audit"
python -m scripts.official_test.review --root "$work" --training "$train" \
    --validation "$prev" --out "$pub"
python -I -S scripts/official_test/check_packet.py "$pub/TEST.zip"
python -I -S - "$pub/TEST.zip" <<'PY'
from hashlib import file_digest
import sys
with open(sys.argv[1], "rb") as stream:
    found = file_digest(stream, "sha256").hexdigest()
if found != "766aeb33b27afd5e21a4a43cbfc3cac1ed1a77e6c1faf1e9307d731d8168d221":
    raise SystemExit("The rebuilt review differs from the published packet")
print("Verified review", found)
PY
