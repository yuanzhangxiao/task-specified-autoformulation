"""Resume a staged study under an inode limit while retaining the first attempt."""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

if __package__:
    from scripts import staged_reader_aces as gpu
else:
    import revision_round_provider as gpu

ROOT = Path("output/staged-reader-20261216")
FILES = [gpu.MANIFEST, gpu.WORKER, gpu.LAUNCHER, gpu.READER]
ENTRY = "resume.py"
WALL = "00:28:00"


def original(root: Path, identity: str) -> dict:
    """Separate terminal reservations from completed calls without replacing either."""
    prior = {}
    reserved = {}
    for path in sorted((root / "job/receipts").glob("*/*.json")):
        row = gpu._parse(path.read_bytes())
        x = row["input"]
        expected = f"{x['arm']}/{x['case']}.{x['index']:04d}.json"
        if (
            x["study"] != identity
            or str(path.relative_to(root / "job/receipts")) != expected
        ):
            raise ValueError("Mismatched original receipt")
        sig = row["sha256"]
        if sig != gpu._sha(
            gpu._encode({k: v for k, v in row.items() if k != "sha256"})
        ):
            raise ValueError("Corrupt original receipt")
        if row["status"] == "reserved":
            if path.with_name(f"{x['case']}.{x['index'] + 1:04d}.json").exists():
                raise ValueError("Reservation has already influenced a later call")
            reserved[expected] = row
        else:
            prior[expected] = row
    if not prior or (root / "job/receipts/complete.json").exists():
        raise ValueError("Expected an interrupted attempt with saved replies")
    return {"study": identity, "prior": prior, "reserved": reserved}


def prepare(root: Path) -> tuple[Path, str]:
    """A separate job identity binds the first attempt to its continuation."""
    identity = gpu.prepare(root)
    seed = original(root, identity)
    folder = root / "recovery/bundle"
    for name in FILES:
        gpu._write(folder / name, (root / "job" / name).read_bytes())
    script = (folder / gpu.LAUNCHER).read_text()
    old = 'python3 "$af_dir/revision_round_provider.py" "$af_dir" "$af_stage" "$af_url"'
    if script.count(old) != 1:
        raise ValueError("Unknown serving launcher")
    script = script.replace(old, 'python3 "$af_dir/resume.py" "$af_dir" "$af_url"')
    gpu._write(folder / "resume.sh", script.replace("00:45:00", WALL).encode())
    gpu._write(folder / ENTRY, Path(__file__).read_bytes())
    gpu._write(folder / "prior.json", gpu._encode(seed))
    filelist = [*FILES, ENTRY, "prior.json", "resume.sh"]
    gpu._write(
        folder / "checks",
        (
            "\n".join(f"{gpu._sha((folder / f).read_bytes())}  {f}" for f in filelist)
            + "\n"
        ).encode(),
    )
    return folder, gpu._sha((folder / "checks").read_bytes())


def _safe(key: str) -> bool:
    return key == "complete.json" or bool(
        re.fullmatch(r"(whole|serial)/[A-Za-z0-9_-]{1,120}\.[0-9]{4}\.json", key)
    )


def restore(folder: Path, target: Path) -> dict:
    """Reconstruct node-local files, never reuse an outstanding continuation call."""
    seed = gpu._parse((folder / "prior.json").read_bytes())
    gpu.load_manifest(folder, seed["study"])
    for name in FILES:
        gpu._write(target / name, (folder / name).read_bytes())
    rows = dict(seed["prior"])
    journal = folder / "progress.jsonl"
    if journal.exists():
        with journal.open("rb") as stream:
            for line in stream:
                record = gpu._parse(line)
                name, row = record["name"], record["row"]
                if name in rows and (
                    rows[name].get("status") != "reserved"
                    or rows[name]["input"] != row["input"]
                ):
                    raise ValueError("Duplicate completed request")
                if (
                    name in seed["reserved"]
                    and row["input"] != seed["reserved"][name]["input"]
                ):
                    raise ValueError("Changed replacement request")
                rows[name] = row
    for name, row in rows.items():
        if not _safe(name):
            raise ValueError("Invalid ledger key")
        gpu._write(target / "receipts" / name, gpu._encode(row))
    return seed


def continue_run(folder: Path, local: Path, reader, send) -> None:
    """Journal reservations and results to a single durable append-only file."""
    seed = restore(folder, local)
    write = gpu._write
    lock = threading.Lock()
    used = len(list((local / "receipts").glob("*/*.json"))) + len(seed["reserved"])
    with (folder / "progress.jsonl").open("ab") as out:

        def publish(path, data, *, replace=False):
            nonlocal used
            key = str(path.relative_to(local / "receipts"))
            value = gpu._parse(data)
            if not _safe(key):
                raise ValueError("Invalid path")
            if key in seed["reserved"] and gpu._encode(value["input"]) != gpu._encode(
                seed["reserved"][key]["input"]
            ):
                raise ValueError("Different replacement request")
            with lock:
                if value.get("status") == "reserved":
                    if used >= gpu.MAX_CALLS:
                        raise ValueError("Total reservation limit exceeded")
                    used += 1
                out.write(gpu._encode({"name": key, "row": value}) + b"\n")
                out.flush()
                os.fsync(out.fileno())
                write(path, data, replace=replace)

        gpu._write = publish
        try:
            gpu.execute(local, seed["study"], reader, send)
        finally:
            gpu._write = write


def install(root: Path, folder: Path) -> None:
    """Keep both attempts, replay the combined records separately on the host."""
    work = root / "recovery"
    for name in ["public.json", "index.json", "novel/prompts.json"]:
        gpu._write(work / name, (root / name).read_bytes())
    seed = restore(folder, work / "job")
    if not (work / "job/receipts/complete.json").exists():
        raise ValueError("Continuation has not finished")
    gpu.replay(work, seed["study"])


def remote(root: Path, action: str) -> None:
    folder, identity = prepare(root)
    dest = "af-reader-restore-" + identity[:18]
    name = "af-r20-" + identity[:8]
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "aces"]
    print(dest, flush=True)
    if action == "prepare":
        return
    if action == "fetch":
        subprocess.run(
            ["scp", "-o", "BatchMode=yes", f"aces:{dest}/progress.jsonl", str(folder)],
            check=True,
        )
        install(root, folder)
        return
    if action == "status":
        command = (
            f"cd {dest} && cat submission/reply submission/stderr; "
            f"sacct -X -n -P -S now-7days --name={name} --format=JobID,State,Elapsed; "
            "wc -l progress.jsonl; tail -n 5 worker-*.out 2>/dev/null || true"
        )
    elif action == "submit":
        subprocess.run([*ssh, f"mkdir -p {dest}"], check=True)
        subprocess.run(
            [
                "rsync",
                "--ignore-existing",
                "-e",
                "ssh -o BatchMode=yes",
                *(
                    str(folder / n)
                    for n in [*FILES, ENTRY, "prior.json", "resume.sh", "checks"]
                ),
                f"aces:{dest}/",
            ],
            check=True,
        )
        command = (
            f"cd {dest} && sha256sum -c checks && "
            "if mkdir submission 2>/dev/null; then "
            f'sbatch --parsable --job-name={name} --output="$PWD/worker-%j.out" '
            '--export=ALL,AF_WAIT_FOR_RANK=0 resume.sh "$PWD" generate '
            ">submission/reply 2>submission/stderr; "
            'rc=$?; cat submission/reply submission/stderr; test "$rc" -eq 0 && '
            'grep -Eq "^[0-9]+" submission/reply || exit 75; '
            "else cat submission/reply submission/stderr; fi"
        )
    else:
        raise ValueError("Unknown transport action")
    subprocess.run([*ssh, command], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    if Path(__file__).name == ENTRY:
        cli.add_argument("folder", type=Path)
        cli.add_argument("endpoint")
        args = cli.parse_args()
        if not re.fullmatch(r"http://127[.]0[.]0[.]1:[0-9]{1,5}", args.endpoint):
            raise ValueError("Expected localhost server")
        import staged_reader

        with (
            (args.folder / ".resume.lock").open("a") as stream,
            tempfile.TemporaryDirectory(dir="/tmp") as local,
        ):
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            continue_run(
                args.folder,
                Path(local),
                staged_reader,
                lambda b: gpu._post(args.endpoint, b),
            )
    else:
        cli.add_argument("action", choices=("prepare", "submit", "status", "fetch"))
        cli.add_argument("--root", type=Path, default=ROOT)
        args = cli.parse_args()
        remote(args.root, args.action)
