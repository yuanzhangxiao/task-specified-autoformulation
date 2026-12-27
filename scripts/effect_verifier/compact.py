"""Use one existing worker for several private job directories under inode pressure."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.graph_release.release import read_json
from scripts.hypothesis_expansion import delivery


def script(job: Path) -> str:
    """Generate a Slurm stdin script. Pass the requested folder in the environment."""
    files = delivery.files(read_json(job / "plan.json"))
    for name, data in files.items():
        path = job / name
        if path.is_symlink() or path.read_bytes() != data:
            raise ValueError("Changed staged files")
    head = 'cd "$1"\nsha256sum --check SHA256SUMS'
    caller = 'python3 provider.py "$PWD" "$url"'
    text = files["run.sh"].decode()
    if text.count(head) != 1 or text.count(caller) != 1:
        raise ValueError("Unknown launcher")
    checks = []
    for line in files["SHA256SUMS"].decode().splitlines():
        digest, name = line.split()
        if name in ("plan.json", "worker.py", "provider.py"):
            location = name if name == "plan.json" else f"../q1/{name}"
            checks.append(f'echo "{digest}  {location}" | sha256sum --check -')
    prologue = [
        'cd "$SLURM_SUBMIT_DIR"',
        "test -f calls.jsonl",
        *checks,
        "export PYTHONDONTWRITEBYTECODE=1",
    ]
    return text.replace(head, "\n".join(prologue)).replace(
        caller, 'python3 -B ../q1/provider.py "$PWD" "$url"'
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    print(script(cli.parse_args().job), end="")
