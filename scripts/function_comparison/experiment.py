"""Combine locked invitation manifests and run the common offline comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback import revise

from . import batch, finish, screening


def aggregate(
    panels: dict[str, tuple[Path, str]], folder: Path, *, verify: bool = False
) -> dict:
    """Strip case, task and file names from the worker queue. Preserve every request."""
    if not panels:
        raise ValueError("Empty comparison")
    roster = {}
    code = screening.version()
    for name, (root, pin) in sorted(panels.items()):
        item = ids.read(root / "precommit.json", pin)
        if item["code"] != code:
            raise ValueError("Different invitation code")
        check = screening.bundle(root, item["cases"], verify=True)
        if check["panel"] != pin:
            raise ValueError("Different case roster")
        for key, tag in item["jobs"].items():
            proposal = p.load(root / "transfer/jobs" / (tag + ".json"), tag)
            if proposal["turn"] != 1:
                raise ValueError("Not an extension plan")
            if verify:
                p.load(folder / "jobs" / (tag + ".json"), tag)
            else:
                batch.put(folder, proposal)
            roster[ids.content_hash([name, key])] = tag
    spec = {
        "panels": {k: v[1] for k, v in panels.items()},
        "screening": code,
        "requests": roster,
        "runner": ids.sha(Path(__file__)),
        "finish": ids.sha(Path(finish.__file__)),
    }
    pin = revise.record(folder, "study", spec, verify)
    bundle = None
    if roster:
        if verify:
            p.load(folder / "bundle.json")
        bundle = batch.seal(folder, pin, roster)
        batch.jobs(folder, bundle)
    return {"study": pin, "batch": bundle, "count": len(roster)}


def prepare(
    root: Path,
    examples: dict[str, screening.Ancestor],
    *,
    broaden: bool,
    verify: bool = False,
) -> dict:
    if not examples:
        raise ValueError("At least one parent is needed")
    cases = {}
    for label in sorted(examples, reverse=verify):
        if not label or Path(label).name != label or label in {".", ".."}:
            raise ValueError("Unsafe case name")
        screen = screening.prepare(
            examples[label], root / "cases" / label, broaden=broaden, verify=verify
        )
        cases[label], _ = screen.seal(root / "transfer")
    return screening.bundle(root, cases, verify=verify)


def decide(
    root: Path,
    key: str,
    expected: str,
    parent: screening.Ancestor,
    transfer: Path,
    *,
    verify: bool = False,
) -> str:
    home = root / "cases" / key
    doc = ids.read(home / "prefix.json", expected)
    replay = verify or (home / "choices.json").exists()
    screen = screening.prepare(parent, home, broaden=doc["broaden"], verify=replay)
    tag, _ = screen.seal(root / "transfer")
    if tag != expected:
        raise ValueError("Changed prefix")
    seal = finish.compete(screen, transfer, tag, reversed_order=verify)
    finish.read_choices(home, seal)
    return seal


def lock(
    root: Path,
    panel: str,
    decisions: dict,
    transfer_digest: str | None,
    *,
    verify: bool = False,
) -> str:
    study = ids.read(root / "precommit.json", panel)
    if (
        decisions.keys() != study["cases"].keys()
        or (study["jobs"] and not transfer_digest)
        or study["code"] != screening.version()
    ):
        raise ValueError("Missing or unregistered choices or evidence")
    required = {}
    for case, seal in sorted(decisions.items()):
        home = root / "cases" / case
        result = ids.read(home / "choices.json", seal)
        if result["prefix"] != study["cases"][case]:
            raise ValueError("Substituted choice")
        arms = finish.read_choices(home, seal)
        required[case] = sorted(arms)
    return revise.record(
        root,
        "selected",
        {
            "panel": panel,
            "transfer": transfer_digest,
            "decisions": decisions,
            "arms": required,
        },
        verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit"))
    parser.add_argument(
        "roster", type=Path, help="JSON map of key to packet, request, base and pin"
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--standard-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--panel")
    a = parser.parse_args()
    items = p.read(a.roster)
    examples = {
        k: screening.Ancestor.load(
            Path(row["packet"]), Path(row["request"]), Path(row["base"]), row["pin"]
        )
        for k, row in items.items()
    }
    if a.stage == "prepare":
        print(
            p.encode(
                prepare(a.root, examples, broaden=not a.standard_only, verify=a.verify)
            ).decode()
        )
        return
    if not a.panel:
        parser.error("Supply the pre-collection --panel digest")
    transfer = a.root / "transfer"
    study = ids.read(a.root / "precommit.json", a.panel)
    pins = study["cases"]
    if set(pins) != set(examples):
        raise ValueError("Different enrollment")
    batch_pin = screening.bundle(a.root, pins, verify=True)["bundle"]
    received = batch.run(transfer, batch_pin) if batch_pin else None
    chosen = {
        k: decide(a.root, k, pins[k], examples[k], transfer, verify=a.verify)
        for k in sorted(pins, reverse=a.verify)
    }
    print(lock(a.root, a.panel, chosen, received, verify=a.verify))


if __name__ == "__main__":
    main()
