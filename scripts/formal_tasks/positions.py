"""Assign numerical symbols by formal declaration position before construction."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.formal_task import Task, decode
from autoformalism.staged_topology import content_hash
from scripts.cross_response.order_control import _write
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold

from . import neutral, prepare

VERSION = "declared-channel-positions-1"
PLAN = Path("docs/PHASE_C_FORMAL_COORDINATES.md")


def number(task: Task, rows: list[dict]) -> tuple[Task, list, dict[str, str]]:
    """Strip user spellings, including names that resemble generated quantities."""
    names = {c.name: f"channel{i:06d}" for i, c in enumerate(task.channels, 1)}
    indexed, values = neutral.substitute(task, rows, names)
    public = {v: k for k, v in names.items()}
    if neutral.substitute(indexed, values, public) != (task, rows):
        raise ValueError("Inexact channel round trip")
    return indexed, values, public


def encode(task: Task, rows: list, copy: int) -> tuple[str, list]:
    """Content-equivalent presentations retain separate receipts."""
    if type(copy) is not int or copy < 0:
        raise ValueError("Invalid duplicate index")
    key = content_hash([VERSION, task.model_dump(), copy])
    text = task.encode(key)
    if decode(text, rows) != task:
        raise ValueError("Changed numerical task")
    return text, rows


def stress(task: Task, rows: list, packet: tuple, copy: int) -> int:
    """Check two independent substitutions before any optimizer can run."""
    keys = sorted(c.name for c in task.channels)
    for order in (keys, list(reversed(keys))):
        aliases = {k: f"signal{i:05d}" for i, k in enumerate(order)}
        other, samples = neutral.substitute(task, rows, aliases)
        for sample in samples:
            for role in neutral.ROLES:
                sample[role] = dict(reversed(list(sample[role].items())))
        new, values, _ = number(other, samples)
        test = encode(new, values, copy)
        if test != packet or content_hash(list(test)) != content_hash(list(packet)):
            raise ValueError("Numerical inputs depend on public symbol spelling")
    return 2


def build(root: Path, public: Path, catalog: Path = prepare.CATALOG) -> dict:
    """Compile only the original public packets. Never read a prior model."""
    cold.separate(root, [public, catalog])
    with _lock(root):
        origin = root / "register"
        info = prepare.prepare(origin, public, catalog)
        copies: Counter[str] = Counter()
        tasks, checks = {}, 0
        dest = root / "compiled"
        if dest.is_symlink():
            raise ValueError("Unexpected link")
        dest.mkdir(exist_ok=True)
        for name, item in sorted(info["tasks"].items()):
            text, rows = release.packet(origin / "compiled" / name)
            if content_hash([text, rows]) != item["public"]:
                raise ValueError("Changed source packet")
            task = decode(text, rows)
            converted, values, back = number(task, rows)
            key = content_hash([converted.model_dump(), values])
            index = copies[key]
            copies[key] += 1
            packet = encode(converted, values, index)
            checks += stress(task, rows, packet, index)
            _write(dest / name, *packet)
            if release.packet(dest / name) != packet:
                raise ValueError("Changed numbered packet")
            tasks[name] = item | {
                "public_names": back,
                "original_public": item["public"],
                "original_training": item["training"],
                "duplicate_index": index,
                "public": content_hash(list(packet)),
                "training": content_hash(values),
                "semantics": content_hash(converted.model_dump()),
                **prepare._check(converted, *packet),
            }
        if {d.name for d in dest.iterdir()} != tasks.keys() or len(
            {q["public"] for q in tasks.values()}
        ) != len(tasks):
            raise ValueError("Wrong roster or duplicate numbered packet")
        pin = locks.pin(
            root,
            {"register": info["artifact_sha256"], "tasks": tasks},
            {
                "version": VERSION,
                "protocol": content_hash(PLAN.read_text()),
                "numbering": content_hash(Path(__file__).read_text()),
                "renaming": content_hash(Path(neutral.__file__).read_text()),
            },
        )
        return sealed_write(
            root / "review.json",
            {
                "plan": pin,
                "register": info["artifact_sha256"],
                "training_only": True,
                "documents": info["documents"],
                "semantics": len({t["semantics"] for t in tasks.values()}),
                "events": info["events"],
                "curves": info["curves"],
                "distinct_packets": len(copies),
                "invariance_checks": checks,
                "tasks": tasks,
            },
        )


def original(root: Path) -> tuple[Path, dict]:
    """Find the signed original declarations for review and display."""
    study = sealed_read(root / "review.json")
    if "register" not in study:
        return root / "compiled", study
    origin = root / "register"
    book = sealed_read(origin / "review.json")
    if (
        study["register"] != book["artifact_sha256"]
        or book["tasks"].keys() != study["tasks"].keys()
    ):
        raise ValueError("Changed interpretation register")
    for name, row in study["tasks"].items():
        raw = book["tasks"][name]
        if row["original_public"] != raw["public"]:
            raise ValueError("Mismatched source")
        text, rows = release.packet(origin / "compiled" / name)
        if content_hash([text, rows]) != row["original_public"]:
            raise ValueError("Changed declaration or event data")
        task, data, names = number(decode(text, rows), rows)
        packet = encode(task, data, row["duplicate_index"])
        if names != row["public_names"] or content_hash(list(packet)) != row["public"]:
            raise ValueError("Incorrect numerical channel binding")
    return origin / "compiled", book


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=prepare.CATALOG)
    args = parser.parse_args()
    built = build(args.root, args.public, args.catalog)
    original(args.root)
    print(
        {k: v for k, v in built.items() if k != "tasks"}
        | {"variants": len(built["tasks"])}
    )
