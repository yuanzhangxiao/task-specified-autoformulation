#!/usr/bin/env bash
# Continue a submitted batch locally. No job submission or inference.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=${AF_LIFESPAN_ROOT:-output/incidence-lifespan-20261214}
counts=${AF_LIFESPAN_COUNTS:-output/incidence-public-20261214/counts.tsv}
python=.venv/bin/python
if [[ $# != 1 || ! ${1:-} =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 ACES_JOB_ID" >&2
    exit 2
fi

"$python" -u - "$1" "$root/batch" "$counts" <<'PY'
from pathlib import Path
import subprocess
import sys
import time

from scripts import prepare_lifespan_proposals as study

job, batch, counts = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

def complete():
    rows = study.api.audit(batch)
    return all(r["status"] not in {"pending", "reserved"} for r in rows.values())

if not (batch / "design.json").is_file():
    raise SystemExit("Missing local lifespan batch design")
study.prepare(counts, batch)
deadline = time.monotonic() + 36 * 3600
while not complete():
    if time.monotonic() >= deadline:
        print("Waited 36 hours. Repeat the command to resume.", file=sys.stderr)
        sys.exit(75)
    command = [
        "ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        "-o", "ControlMaster=no", "-o", "ControlPath=none", "aces",
        f"sacct -X -n -P -j {job} --format=State%30",
    ]
    state = ""
    try:
        reply = subprocess.run(command, text=True, stdout=subprocess.PIPE, timeout=90)
        if reply.returncode == 0:
            state = reply.stdout.strip().rstrip("|")
    except subprocess.TimeoutExpired:
        pass
    print(time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
          "ACES", job, state or "accounting unavailable")
    if state == "COMPLETED":
        # The transport derives the remote directory from the local manifest
        # and verifies receipt identity, response digests and schema.
        study.api.remote(batch, "fetch")
        if not complete():
            raise SystemExit("Incomplete ACES receipts. No forecasts produced.")
        break
    if state.startswith(("FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "PREEMPTED",
                         "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE", "REVOKED")):
        raise SystemExit(f"Inspect terminal ACES job {job} before continuing")
    time.sleep(max(0, min(300, deadline - time.monotonic())))
PY

for tail in 2 1 3; do
    "$python" -m scripts.run_lifespan_revision "$counts" "$root/batch" \
        "$root/frozen/fresh-$tail" --tail "$tail"
done
"$python" -m scripts.report_lifespan "$root" --fresh
