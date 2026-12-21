"""Submit an immutable prompt batch, excluding nodes with observed GPU failures."""

from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "aces"]
EXCLUDE = "ac042,ac096,ac098"


def submit(root: Path) -> None:
    """Use the transport's existing identity, status and download protocol.

    Only the public prompt manifest and four checked worker files leave the
    machine. The remote directory guard prevents a second submission even
    when the original scheduler acknowledgment is missing.
    """
    plan = api._load(root)
    files = sorted(worker.FILES | {"generate.json"})
    for f, source in api.SOURCES.items():
        if api._sha(root / f) != api._sha(source):
            raise ValueError("Worker differs from local source")
    key = api.digest(plan)[:24]
    path = f"{api.GROUP}/af-public-20b-{key}"
    job = f"af-p20-{key[:8]}"
    sums = "\n".join(f"{api._sha(root / f)}  {f}" for f in files)
    print(job, path, len(plan["requests"]), flush=True)
    subprocess.run([*SSH, f"mkdir -p {shlex.quote(path)}"], check=True)
    subprocess.run(
        [
            "rsync",
            "--ignore-existing",
            "-e",
            " ".join(SSH[:-1]),
            *(str(root / f) for f in files),
            f"aces:{path}/",
        ],
        check=True,
    )
    launch = shlex.join(
        [
            "sbatch",
            "--parsable",
            f"--job-name={job}",
            f"--exclude={EXCLUDE}",
            "--export=ALL,AF_WAIT_FOR_RANK=0",
            f"--output={path}/worker-%j.out",
            "run_revision_round_20b.sh",
            path,
            "generate",
        ]
    )
    command = f"""set -eu
cd {shlex.quote(path)}
printf '%s\\n' {shlex.quote(sums)} | sha256sum -c -
if ! mkdir submission 2>/dev/null; then
    echo 'Submission intent exists. Check status.'
    exit 75
fi
printf '%s\\n' {shlex.quote(launch)} >submission/intent
{launch} >submission/reply 2>submission/stderr || {{ cat submission/stderr; exit 75; }}
cat submission/reply submission/stderr
grep -Eq '^[0-9]+(;[^ ]+)?$' submission/reply || exit 75"""
    subprocess.run([*SSH, command], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["submit", "status", "fetch"])
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    if args.action == "submit":
        submit(args.root / "20b")
    else:
        api.remote(args.root / "20b", args.action)
