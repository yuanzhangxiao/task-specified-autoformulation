"""Freeze independent, name-blinded copies of structured training packets."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.formal_task import Task, decode
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision.audit import panel_id
from scripts.cross_response.order_control import _write
from scripts.graph_release import locks, release
from scripts.graph_rename.fit import ROLES
from scripts.orion_grouped import cold


def substitute(
    task: Task, rows: list[dict], names: dict[str, str]
) -> tuple[Task, list]:
    """Map channel references, never quantities, units, role words or predicates."""
    if {c.name for c in task.channels} != names.keys() or len(
        set(names.values())
    ) != len(names):
        raise ValueError("Need a bijection of public symbols")

    def bind(value):
        if isinstance(value, dict):
            return {k: v if k == "kind" else bind(v) for k, v in value.items()}
        if isinstance(value, list):
            return [bind(v) for v in value]
        return names[value] if value is not None else None

    values = task.model_dump()
    for c in values["channels"]:
        c["name"] = names[c["name"]]
    values["mechanisms"] = bind(values["mechanisms"])
    new = [
        r | {role: {names[x]: v for x, v in r[role].items()} for role in ROLES}
        for r in rows
    ]
    return Task.model_validate(values), new


def rename(text: str, rows: list[dict]) -> tuple[str, list, dict]:
    task = decode(text, rows)
    symbols = sorted(c.name for c in task.channels)
    prefix = "signal"
    while any(k.startswith(prefix) for k in symbols):
        prefix += "x"
    names = {k: f"{prefix}{i:05d}" for i, k in enumerate(symbols)}
    masked, other = substitute(task, rows, names)
    restored = substitute(masked, other, {v: k for k, v in names.items()})
    if restored != (task, rows) or panel_id(rows) != panel_id(other):
        raise ValueError("Changed numerical data or constraints under renaming")
    label = content_hash(["neutral-document", text.splitlines()[1]])
    return masked.encode(label), other, names


def blind(root: Path, out: Path) -> dict:
    """Never consult a fitted choice. Change directory and document identity too."""
    cold.separate(out, [root])
    reference = sealed_read(root / "review.json")
    with _lock(out):
        dest = out / "compiled"
        if dest.is_symlink():
            raise ValueError("Unexpected link")
        dest.mkdir(exist_ok=True)
        items = {}
        for k, spec in reference["tasks"].items():
            text, rows = release.packet(root / "compiled" / k)
            if content_hash([text, rows]) != spec["public"]:
                raise ValueError("Changed formal inputs")
            masked, other, names = rename(text, rows)
            digest = content_hash([masked, other])
            tag = "packet_" + digest[:16]
            if tag in items:
                raise ValueError("Duplicate blind packet")
            _write(dest / tag, masked, other)
            if release.packet(dest / tag) != (masked, other):
                raise ValueError("Changed blind packet")
            items[tag] = {
                "original": k,
                "names": names,
                "public": digest,
                "panel": panel_id(rows),
                "previous": spec["public"],
            }
        if not items or set(items) != {p.name for p in dest.iterdir()}:
            raise ValueError("Different blinded roster")
        pin = locks.pin(
            out,
            {"source": reference["artifact_sha256"]},
            {"neutral": content_hash(Path(__file__).read_text())},
        )
        return sealed_write(out / "pairs.json", {"plan": pin, "pairs": items})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = blind(args.root, args.out)
    print({"pairs": len(result["pairs"]), "digest": result["artifact_sha256"]})
