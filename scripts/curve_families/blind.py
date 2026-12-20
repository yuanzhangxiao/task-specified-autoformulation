"""Blind proposal check and proposal exchange on synthetic controls only.

The names, generating functions, supplied alternatives and fresh schedules
stay local. Use every donor on every fitted parent, even unsuccessful donors.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as provider
from scripts.graph_release import locks

from . import fit, positive, prepare, run


def _code() -> dict:
    return {
        "solver": run.identity(),
        "local": {
            m.name: content_hash(m.read_text())
            for m in (Path(__file__), Path(positive.__file__))
        },
    }


def _cases() -> dict:
    return {f"e{i:02d}": name for i, name in enumerate(positive.TRUTHS)}


def stage(root: Path) -> dict:
    """Build exactly one anonymous prompt for each simulated training set."""
    with _lock(root):
        tasks = {}
        messages = {}
        for tag, name in _cases().items():
            box = positive.make(name)
            tasks[name] = {"label": tag, "training": content_hash(box)}
            messages[tag] = prepare.request(box["case"], box["patterns"])
        pin = locks.pin(root, {"tasks": tasks}, _code())
        batch = provider.prepare(root / "20b", messages, keep_order=True)
        return sealed_write(
            root / "index.json",
            {"plan": pin, "tasks": tasks, "batch": content_hash(batch)},
        )


def _fits(root: Path, name: str, index: dict, sources: dict, pin: str) -> dict:
    """Fit every set of proposed forms before scoring on any fresh schedules."""
    box = positive.make(name)
    if content_hash(box) != index["tasks"][name]["training"]:
        raise ValueError("Different training data")
    root.mkdir(exist_ok=True)
    parent = locks.stage(root, "reference", pin, partial(fit.reference, box["case"]))
    models = {}
    for donor, idea in sources.items():
        path = root / donor
        path.mkdir(exist_ok=True)
        key = content_hash([pin, donor, idea, parent])
        models[donor] = locks.stage(
            path,
            "result",
            key,
            partial(run.matched, path, key, box, parent, "proposed", idea),
        )
    return {"reference": parent, "models": models}


def score(root: Path) -> dict:
    """Use the original prompt on the diagonal and all other donors off it."""
    index = stage(root)
    sources = run.suggestions(root, index)
    out = root / "fits"
    with _lock(out):
        pin = locks.pin(
            out, {"index": index["artifact_sha256"], "sources": sources}, _code()
        )
        fixed = {
            tag: _fits(out / tag, name, index, sources, content_hash([pin, tag]))
            for tag, name in _cases().items()
        }
        cells = {}
        for tag, name in _cases().items():
            scale = fixed[tag]["reference"]["report"]["fit"]["scales"]["y"]
            fresh, _ = positive.simulate(name, 418, 6)
            cells[name] = {
                donor: {
                    "own": donor == tag,
                    "solves": item["solves"],
                    "training": item["scores"]["nmse"],
                    "fresh": positive.score(item["selected"], fresh, scale),
                    "terms": item["edits"],
                }
                for donor, item in fixed[tag]["models"].items()
            }
        if sources != run.suggestions(root, index):
            raise ValueError("Different proposal receipts")
        return sealed_write(
            out / "summary.json", {"plan": pin, "cases": cells, "donors": sources}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["stage", "score"])
    cli.add_argument("--root", required=True, type=Path)
    args = cli.parse_args()
    result = stage(args.root) if args.action == "stage" else score(args.root)
    print(result["artifact_sha256"])
    for label, record in result.get("cases", {}).items():
        print(label, {k: v["fresh"] for k, v in record.items()})
