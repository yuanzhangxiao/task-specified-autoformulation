#!/usr/bin/env bash
# Run from the local checkout. Never submits or repeats any inference.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=output/orion-protected-readout-20261214
python=.venv/bin/python
job=${1:-}
if [[ ! "$job" =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 ACES_JOB_ID" >&2
    exit 2
fi
"$python" -m scripts.prepare_protected_readout
pending=$("$python" - "$root/gpu" <<'PY'
from pathlib import Path
import sys
from scripts.prompt_20b_transport import audit
rows = audit(Path(sys.argv[1]))
print(int(any(r["status"] in {"pending", "reserved"} for r in rows.values())))
PY
)
if [[ "$pending" == 1 ]]; then
    # Sleep locally. Login sessions can close during a long queue wait.
    # The transport binds the remote path to the local request digest.
    failures=0
    until_time=$((SECONDS + 28800))
    while true; do
        if (( SECONDS >= until_time )); then
            echo "Waited eight hours. Re-run the same command to resume." >&2
            exit 75
        fi
        if ! state=$(ssh -n -o BatchMode=yes -o ConnectTimeout=10 \
            -o ServerAliveInterval=20 -o ServerAliveCountMax=3 aces \
            "sacct -X -n -P -j $job --format=State"); then
            failures=$((failures + 1))
            echo "Could not check ACES $job ($failures/3)" >&2
            if (( failures >= 3 )); then exit 1; fi
            sleep 120
            continue
        fi
        failures=0
        echo "$(date -u) ACES $job $state"
        case "$state" in
            COMPLETED) break ;;
            PENDING|RUNNING|CONFIGURING|COMPLETING) sleep 120 ;;
            *) echo "Check ACES $job before retrieving receipts" >&2; exit 1 ;;
        esac
    done
    "$python" -m scripts.prompt_20b_transport fetch --root "$root/gpu"
fi
"$python" -m scripts.run_protected_readout
"$python" -m scripts.report_protected_readout
"$python" -m scripts.audit_readout_lags
"$python" - "$root/summary.json" <<'PY'
from pathlib import Path
import json
import sys
from scripts.run_protected_readout import f
for name, row in f.sealed_read(Path(sys.argv[1]))["parents"].items():
    if "abstained" in row:
        print(name, row["abstained"])
        continue
    print(name, "diagnostic only" if row["diagnostic_only"] else "primary")
    print(json.dumps(row["protected"]["arms"], indent=2))
PY
