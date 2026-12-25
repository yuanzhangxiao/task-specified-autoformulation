"""Checkpoint the public designs, then release measurements and labels in order."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.ordered_assessment import storage
from scripts.probabilistic_assessment import study

from . import systems


def _make(folder: Path):
    """Regeneration is cheap. Only the custodian computes the unreleased arrays."""
    packets, values, answers = {}, {}, {}
    for draw in systems.draws():
        name = draw.identifier
        if name in packets:
            raise ValueError("Repeated system")
        packets[name] = storage.export(
            folder / "public" / (name + ".json"), draw.public
        )
        values[name] = draw.outcomes
        answers[name] = draw.truth
    manifest = storage.export(folder / "manifest.json", packets)
    protocol = {
        "manifest": manifest,
        "n": len(packets),
        "measurements": content_hash(values),
        "labels": content_hash(answers),
        "source": ids.sha(Path(systems.__file__)),
        "protocol": ids.sha(Path(__file__)),
    }
    receipt = storage.export(folder / "protocol.json", protocol)
    return (
        {"manifest": manifest, "protocol": receipt, "n": len(packets)},
        values,
        answers,
    )


def run(
    stage: str,
    folder: Path,
    root: Path | None = None,
    protocol: str | None = None,
    bank: str | None = None,
    results: str | None = None,
) -> dict:
    if stage not in ("design", "measure", "label") or (
        root is not None,
        protocol is not None,
        bank is not None,
        results is not None,
    ) != ((stage != "design",) * 3 + (stage == "label",)):
        raise ValueError(
            "Provide bank and protocol after design, results for label only"
        )
    with _lock(folder):
        if stage != "design":
            storage.read(folder / "protocol.json", protocol)
        summary, b, key = _make(folder)
        if stage == "design":
            return summary
        roster = summary["manifest"]
        if ids.sha(root / "bank.json") != bank:
            raise ValueError("Different bank")
        verified = study.run("issue", folder, root, roster)
        if verified["bank"] != bank:
            raise ValueError("Different forecast after replay")
        if stage == "measure":
            raw = storage.export(folder / "b.json", b)
            release = storage.export(
                folder / "measurement-receipt.json",
                {"bank": bank, "protocol": protocol, "outcomes": raw},
            )
            return {"outcomes": raw, "release": release}
        raw = ids.sha(folder / "b.json")
        expected = {"bank": bank, "protocol": protocol, "outcomes": raw}
        if (
            ids.sha(root / "results.json") != results
            or storage.read(
                folder / "measurement-receipt.json",
                ids.sha(folder / "measurement-receipt.json"),
            )
            != expected
            or content_hash(storage.read(folder / "b.json", raw)) != content_hash(b)
        ):
            raise ValueError("Different results, release or measurements")
        measured = study.run("assess", folder, root, roster, bank=bank, outcomes=raw)
        if measured["results"] != results or measured["count"] != len(key):
            raise ValueError("Different decision roster")
        token = storage.export(folder / "labels.json", key)
        receipt = storage.export(
            folder / "label-receipt.json",
            {**expected, "results": results, "labels": token},
        )
        return {"labels": token, "release": receipt}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["design", "measure", "label"])
    cli.add_argument("--folder", type=Path, required=True)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--protocol")
    cli.add_argument("--bank")
    cli.add_argument("--results")
    print(json.dumps(run(**vars(cli.parse_args())), indent=2))


if __name__ == "__main__":
    main()
