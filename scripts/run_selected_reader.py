"""Paired public interpretation with common packets and one ACES job per model."""

import argparse
import subprocess
from pathlib import Path

from autoformalism.research import short_specification as short
from scripts import selected_reader_worker as worker
from scripts import staged_reader_aces as api

ROOT = Path("output/selected-reader-v1")
SIZES = tuple(worker.REVISIONS)


def sources(root: Path) -> dict[str, Path]:
    """Resolve the two existing public sets and a separately supplied new set."""
    return {
        "influences": Path("output/formal-reader-20261216/blind"),
        "mixed": Path("output/staged-reader-20261216/novel"),
        "fresh": root / "fresh",
    }


def cohort(root: Path) -> tuple[dict, dict]:
    """Retain the old list question exactly. Exclude labels and case identifiers."""
    documents = {}
    for group, path in sources(root).items():
        inputs = api._parse((path / "prompts.json").read_bytes())
        for name, public in inputs.items():
            documents[f"{group}/{name}"] = short.packet(
                public["text"], public["channels"]
            )
    keys = sorted(documents, key=lambda k: api._sha(api._encode(documents[k])))
    mapping = {f"c{i:03}": k for i, k in enumerate(keys)}
    tasks = {n: documents[k] for n, k in mapping.items()}
    api._validate({n: {"data": v["data"], "spans": None} for n, v in tasks.items()})
    return tasks, mapping


def launcher(size: str) -> str:
    """Retain the known serving environment, pin each size and tensor parallelism."""
    count = {"20b": 1, "120b": 2}[size]
    text, sep, _ = api.TEMPLATE.read_text().partition(
        'python3 "$af_dir/revision_round_provider.py"'
    )
    if not sep:
        raise ValueError("Unknown template")
    for before, after in [
        ("gpu:h100:1", f"gpu:h100:{count}"),
        ("--cpus-per-task=8", f"--cpus-per-task={8 * count}"),
        ("--mem=64G", f"--mem={64 * count}G"),
        ("00:40:00", "00:20:00"),
        ("--max-num-seqs 1 ", f"--max-num-seqs 12 --tensor-parallel-size {count} "),
        (api.REVISION, worker.REVISIONS[size]),
        ("gpt-oss-20b", f"gpt-oss-{size}"),
    ]:
        if before not in text:
            raise ValueError("Changed serving environment")
        text = text.replace(before, after)
    return text + 'python3 -B "$af_dir/selected_reader_worker.py" "$af_dir" "$af_url"\n'


def prepare(root: Path, size: str) -> tuple[Path, str, dict]:
    """Bind the public text and executable sources to a model revision."""
    tasks, mapping = cohort(root)
    api._write(root / "index.json", api._encode(mapping))
    files = {
        p.name: p.read_bytes()
        for p in map(
            Path,
            (
                api.__file__,
                worker.__file__,
                worker.reader.__file__,
                worker.reader.stages.__file__,
            ),
        )
    }
    files["launch.sh"] = launcher(size).encode()
    plan = {
        "size": size,
        "revision": worker.REVISIONS[size],
        "tasks": tasks,
        "files": {key: api._sha(v) for key, v in files.items()},
    }
    files["generate.json"] = api._encode(plan)
    folder = root / size
    for key, v in files.items():
        api._write(folder / key, v)
    return folder, api._sha(files["generate.json"]), files


def freeze(root: Path, size: str) -> dict:
    """Require a completed job and reconstruct its full output from the journal."""
    folder, identity, _ = prepare(root, size)
    records = worker.run(folder, identity)
    api._write(
        folder / "frozen.json", api._encode({"study": identity, "records": records})
    )
    print(size, identity, len(records))
    return records


def remote(root: Path, size: str, action: str) -> None:
    """Permit one submission per study, even if the scheduler reply is lost."""
    folder, identity, files = prepare(root, size)
    name = f"af-sel-{size}-{identity[:8]}"
    dest = f"/scratch/user/u.yx126462/{name}"
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "aces"]
    print(name, flush=True)
    if action == "status":
        command = (
            f"cd {dest} && cat intent/reply intent/err; "
            f'squeue -h -u "$USER" -n {name} -o "%i %T %R"; '
            f"sacct -X -n -P -S now-5days --name={name} --format=JobID,State,Elapsed; "
            "tail -n 3 worker-*.out 2>/dev/null || true; "
            "wc -l journal.jsonl 2>/dev/null || true; "
            "test ! -e completed.json || cat completed.json"
        )
    elif action == "submit":
        subprocess.run([*ssh, f"mkdir -p {dest}"], check=True)
        subprocess.run(
            [
                "rsync",
                "--ignore-existing",
                "-e",
                "ssh -o BatchMode=yes",
                *(str(folder / f) for f in files),
                f"aces:{dest}/",
            ],
            check=True,
        )
        checks = "\n".join(f"{api._sha(data)}  {key}" for key, data in files.items())
        command = (
            f"cd {dest} && printf '%s\\n' '{checks}' | sha256sum -c - && "
            "if mkdir intent; then "
            f"sbatch --parsable --job-name={name} "
            f"--export=ALL,AF_SELECTION_ID={identity} "
            f"--output={dest}/worker-%j.out launch.sh {dest} generate "
            ">intent/reply 2>intent/err; "
            "rc=$?; cat intent/reply intent/err; "
            'if [ "$rc" -ne 0 ]; then exit "$rc"; fi; '
            "grep -Eq '^[0-9]+(;[^ ]+)?$' intent/reply || exit 75; "
            "elif test -d intent; then cat intent/reply intent/err; else exit 1; fi"
        )
    elif action == "fetch":
        subprocess.run(
            [
                "scp",
                "-o",
                "BatchMode=yes",
                f"aces:{dest}/completed.json",
                f"aces:{dest}/journal.jsonl",
                str(folder) + "/",
            ],
            check=True,
        )
        freeze(root, size)
        return
    else:
        return
    subprocess.run([*ssh, command], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action", choices=["prepare", "submit", "status", "fetch", "freeze"]
    )
    cli.add_argument("size", choices=SIZES)
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.action == "freeze":
        freeze(args.root, args.size)
    else:
        remote(args.root, args.size, args.action)
