"""Continue a quota-interrupted ACES batch with one archived receipt set."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path

from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.curve_families import grammar
from scripts.interaction_evidence.aces import EXCLUDE, SSH

from . import packets


def location(root: Path) -> tuple[str, str]:
    key = api.digest(api._load(root))[:24]
    return f"{api.GROUP}/af-public-20b-{key}", f"af-shape-continuations-v1/{key}"


def command(root: Path, job: int) -> str:
    """Require accounting for the prior failure, and an exclusive new directory."""
    source, dest = location(root)
    names = sorted(worker.FILES | {"generate.json"})
    for k, v in api.SOURCES.items():
        if api._sha(v) != api._sha(root / k):
            raise ValueError("Changed worker")
    sums = shlex.quote("\n".join(f"{api._sha(root / n)}  {n}" for n in names))
    if not isinstance(job, int) or job < 1:
        raise ValueError("Invalid job identifier")
    header = "\n".join(
        line
        for line in (root / "run_revision_round_20b.sh").read_text().splitlines()
        if line.startswith("#SBATCH")
    )
    return f"""set -eu
umask 077
old={shlex.quote(source)}
new="/scratch/user/$USER/{dest}"
cd "$old"
test "$(cut -d';' -f1 submission/reply)" = "{job}"
test "$(sacct -X -nP -j {job} --format=State)" = "FAILED"
grep -q 'Disk quota exceeded' worker-{job}.out
printf '%s\\n' {sums} | sha256sum -c -
mkdir -p "$(dirname "$new")"
mkdir "$new"
cd "$new"
touch worker.log records.tgz
sbatch --parsable --no-requeue --job-name=af-resume-{dest[-8:]} \\
  --exclude={EXCLUDE} --export=ALL,AF_WAIT_FOR_RANK=0 --open-mode=append \\
  --output="$new/worker.log" >reply 2>stderr <<'AF_CONTINUATION'
#!/bin/bash
{header}
set -eu
umask 077
old={shlex.quote(source)}
new="/scratch/user/$USER/{dest}"
tmp=$(mktemp -d "/tmp/af-resume-$SLURM_JOB_ID.XXXXXX")
cd "$tmp"
for f in {" ".join(names)}; do cp -p "$old/$f" .; done
printf '%s\\n' {sums} | sha256sum -c -
if [ -d "$old/generate-responses" ]; then
    cp -pr "$old/generate-responses" .
    diff -qr "$old/generate-responses" generate-responses
fi
archive() {{
    if [ -d generate-responses ]; then
        tar -czf "$new/records.tgz" generate-responses
        tar -tzf "$new/records.tgz" >/dev/null
    fi
}}
trap archive EXIT
bash "$tmp/run_revision_round_20b.sh" "$tmp" generate
AF_CONTINUATION
cat reply stderr
grep -Eq '^[0-9]+(;[^ ]+)?$' reply"""


def restore(root: Path, content: bytes) -> dict:
    """Verify and merge only known receipt basenames, without extracting paths."""
    plan = api._load(root)
    expected = {f"generate-responses/{k}.json" for k in plan["requests"]}
    saved = {}
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as archive:
        for entry in archive:
            if entry.name in ("generate-responses", "generate-responses/.lock"):
                continue
            if (
                entry.name not in expected
                or entry.name in saved
                or not entry.isfile()
                or entry.size > 2_000_000
            ):
                raise ValueError("Unexpected receipt archive member")
            saved[entry.name] = archive.extractfile(entry).read()
    if set(saved) != expected:
        raise ValueError("Missing continued receipt")
    with tempfile.TemporaryDirectory(dir=root) as work:
        temp = Path(work)
        for name in [*worker.FILES, "generate.json"]:
            (temp / name).write_bytes((root / name).read_bytes())
        (temp / "generate-responses").mkdir()
        for name, record in saved.items():
            (temp / name).write_bytes(record)
            if (root / name).exists() and (root / name).read_bytes() != record:
                raise ValueError("Conflicting receipt")
        result = api.audit(temp)
        (root / "generate-responses").mkdir(exist_ok=True)
        for name in saved:
            if not (root / name).exists():
                os.link(temp / name, root / name)
    return {k: v["status"] for k, v in result.items()}


def fetch(root: Path, job: int) -> None:
    """Return only a completed, checked archive over the read-only connection."""
    _, dest = location(root)
    cmd = f"""set -eu
cd "/scratch/user/$USER/{dest}"
if [ "$(cut -d';' -f1 reply)" != "{int(job)}" ]; then
    test -z "$(cat reply)"
    grep -q "Socket timed out" stderr
fi
actual=$(sacct -X -nP -j {int(job)} --format=State,JobName%40,User%32)
test "$actual" = "COMPLETED|af-resume-{dest[-8:]}|$USER"
cat records.tgz"""
    data = subprocess.run([*SSH, cmd], check=True, stdout=subprocess.PIPE).stdout
    print(restore(root, data))


def records(root: Path) -> tuple[dict, dict]:
    """Read validated training packets with a conservative missing-receipt policy.

    An interrupted reservation consumed its prompt slot. Never substitute an
    answer or infer the cost. An entirely unattempted request still blocks.
    """
    saved, cases = packets.read(root, replies=False)
    for slug, labels in packets.assignment():
        folder = root / slug / "20b"
        parsed, log = api._collect(folder)
        for label, item in labels.items():
            status = log[label]["status"]
            if status == "pending":
                raise ValueError("Incomplete response inventory")
            path = folder / "generate-responses" / (label + ".json")
            receipt = json.loads(path.read_text())
            seconds = receipt.get("seconds")
            if status == "reserved":
                if seconds is not None or "response" in receipt:
                    raise ValueError("Ambiguous incomplete receipt")
            elif (
                status not in ("valid", "invalid", "provider_error")
                or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds)
                or seconds < 0
            ):
                raise ValueError("Invalid receipt timing or status")
            forms = [parsed[label][k] for k in grammar.SLOTS] if label in parsed else []
            cases[item["case"]]["draws"][str(item["draw"])] = {
                **log[label],
                "forms": forms,
                "seconds": seconds,
                "seed": item["seed"],
                "batch": slug,
                "label": label,
                "digest": api._sha(path),
            }
    if any(
        len({d["seed"] for d in r["draws"].values()}) != packets.config()["draws"]
        for r in cases.values()
    ):
        raise ValueError("Missing or repeated request seed")
    return saved, cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("resume", "fetch"))
    cli.add_argument("root", type=Path)
    cli.add_argument("job", type=int)
    args = cli.parse_args()
    root = args.root / "20b"
    if args.action == "resume":
        subprocess.run([*SSH, command(root, args.job)], check=True)
    else:
        fetch(root, args.job)
