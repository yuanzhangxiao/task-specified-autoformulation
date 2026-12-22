"""Quota fallback for an uploaded ACES batch, before any submission.

A single regular file reserves the same path as the directory in the
standard launcher. Slurm runs the checked worker unchanged on node storage.
Each reported completion checkpoints the raw receipts in a small archive.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.interaction_evidence.aces import EXCLUDE, SSH
from scripts.shape_arguments.resume import restore

from . import dispatch


def destination(root: Path):
    d = sealed_read(root / "dispatch/destination.json")
    home = root / "dispatch" / "20b"
    digest = api.digest(api._load(home))
    if d["worker"] != digest or Path(d["root"]).name != Path(api.GROUP).name:
        raise ValueError("Changed remote manifest")
    return home, d["root"] + "/af-public-20b-" + digest[:24], "af-p20-" + digest[:8]


def command(home, directory, name):
    names = sorted(worker.FILES | {"generate.json"})
    for k, v in api.SOURCES.items():
        if api._sha(v) != api._sha(home / k):
            raise ValueError("Changed worker code")
    sums = shlex.quote("\n".join(f"{api._sha(home / n)}  {n}" for n in names))
    header = "\n".join(
        s
        for s in (home / "run_revision_round_20b.sh").read_text().splitlines()
        if s.startswith("#SBATCH")
    )
    return f"""set -euo pipefail
umask 077
cd {shlex.quote(directory)}
printf '%s\\n' {sums} | sha256sum -c -
test ! -e submission
test ! -e generate-responses
set -C
printf '%s\\n' {shlex.quote(name)} >submission
: >worker.log
: >records.tgz
: >current.tgz
sbatch --parsable --no-requeue --job-name={shlex.quote(name)} \\
 --exclude={EXCLUDE} --export=ALL,AF_WAIT_FOR_RANK=0 --open-mode=append \\
 --output="$PWD/worker.log" >reply 2>stderr <<'AF_LOCAL'
#!/bin/bash
{header}
set -euo pipefail
umask 077
base={shlex.quote(directory)}
tmp=$(mktemp -d "/tmp/af-rollout-$SLURM_JOB_ID.XXXXXX")
cd "$tmp"
for f in {" ".join(names)}; do cp -p "$base/$f" .; done
printf '%s\\n' {sums} | sha256sum -c -
checkpoint() {{
    if compgen -G 'generate-responses/*.json' >/dev/null; then
        tar -czf "$base/current.tgz" generate-responses/*.json
        tar -tzf "$base/current.tgz" >/dev/null
        cat "$base/current.tgz" >"$base/records.tgz"
    fi
}}
trap checkpoint EXIT
bash "$tmp/run_revision_round_20b.sh" "$tmp" generate | while read -r row; do
    printf '%s\\n' "$row"
    checkpoint
done
AF_LOCAL
cat reply stderr
grep -Eq '^[0-9]+(;[^ ]+)?$' reply"""


def run(root: Path, action: str):
    home, path, name = destination(root)
    if action == "submit":
        cmd = command(home, path, name)
        subprocess.run(["bash", "-n"], input=cmd.encode(), check=True)
        subprocess.run([*SSH, cmd], check=True)
    elif action == "status":
        cmd = f"""cd {shlex.quote(path)} && cat submission reply stderr
squeue -u "$USER" -n {name} -o '%i %T %R'
sacct -X -n -S now-7days --name={name} --format=JobID,State,Elapsed
tail -n 20 worker.log"""
        subprocess.run([*SSH, cmd], check=True)
    elif action == "fetch":
        cmd = f"""set -eu
cd {shlex.quote(path)}
test "$(cat submission)" = {name}
test "$(sacct -X -nP -S now-7days --name={name} --format=State)" = "COMPLETED"
tar -tzf records.tgz >/dev/null
cat records.tgz"""
        data = subprocess.run([*SSH, cmd], check=True, stdout=subprocess.PIPE).stdout
        print(restore(home, data))
        print(dispatch.restore(root)["artifact_sha256"])
    else:
        raise ValueError("Unknown command")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "status", "fetch"))
    cli.add_argument("root", type=Path)
    a = cli.parse_args()
    run(a.root, a.action)
