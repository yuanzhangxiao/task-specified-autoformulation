"""Trace notation dependence in public reading, fixed graphs and data evidence.

Re-run only the stages under test. No model is refitted. The input packets
and numerical recommendations are read-only, including the original prompts.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.graph_release.topology import Fact, Graph
from scripts.graph_rename import fit as notation

from . import cohort, controls, decision, evidence, frontier, sheets


def contract(c: dict, rename: dict) -> dict:
    """Change source and destination names, never the type or edge direction."""

    def clause(facts):
        return sorted(
            (rename.get(x, x), rename.get(y, y), kind) for x, y, kind in facts
        )

    return {
        "scope": c["scope"],
        "targets": sorted(rename.get(y, y) for y in c["targets"]),
        "required": sorted(clause(q) for q in c["required"]),
        "excluded": clause(c["excluded"]),
        **{
            k: {rename.get(y, y): v for y, v in c[k].items()}
            for k in ("gaussian_sd", "absolute_bounds")
        },
    }


def paths(model: dict, rename: dict) -> bool | None:
    """Relabel the saved graph including initial edges. Compare reachable facts."""
    intent = evidence.support(model)
    if intent is None:
        return None
    rhs = model["dependencies"]
    states = set(model["initials"])
    names = set(rhs) | {x for sources in rhs.values() for x in sources} | set(rename)

    def key(x):
        return rename.get(x, x)

    if len(set(map(key, names))) != len(names):
        raise ValueError("Conflicting graph identifiers")
    graph = Graph(
        frozenset(map(key, states)),
        frozenset((key(x), key(y)) for y, inputs in rhs.items() for x in inputs),
        frozenset((key(x), key(y)) for x, y in evidence._starts(model, states)),
    )
    expected = {Fact(key(x), key(y), kind) for x, y, kind in intent}
    return graph.support(frozenset(map(key, model["layout"]["initial"]))) == expected


def limits(rows: list[dict], rename: dict) -> dict:
    """Compare every numerical floor and its witness in the same notation."""
    item = frontier.assess(rows)

    def relabel(q):
        out = {}
        for y, p in q["per_target"].items():
            k = rename.get(y, y)
            witness = p["example"]
            out[k] = p | {"example": witness | {"target": k} if witness else None}
        return q | {"per_target": out}

    return {
        "scale": {rename.get(y, y): s for y, s in item["scale"].items()},
        "available": relabel(item["available"]),
        "inputs": {
            rename.get(u, u): {k: relabel(q) for k, q in d.items()}
            for u, d in item["inputs"].items()
        },
    }


def judgments(rows: list[dict], rename: dict) -> dict:
    return {
        (b, rename.get(u, u), op): (w["judgement"], w["action"])
        for b, entry in controls.assess(rows).items()
        for u, d in entry["inputs"].items()
        for op, w in d["translations"].items()
    }


def compare(text: str, rows: list[dict], model: dict) -> dict:
    """Hold channel roles and values fixed. Compare the layers separately."""
    rewritten, other, mapping = notation.rename(text, rows)
    before = contract(evidence.public(text, rows), mapping)
    after = contract(evidence.public(rewritten, other), {})
    a, b = judgments(rows, mapping), judgments(other, {})
    if a.keys() != b.keys():
        raise ValueError("Changed the number or meaning of comparison cases")
    return {
        "original": before["scope"],
        "renamed": after["scope"],
        "same_projection": before == after,
        "same_graph_paths": paths(model, mapping),
        "same_floors": limits(rows, mapping) == limits(other, {}),
        "decisions": len(a),
        "same_decisions": sum(v == b[k] for k, v in a.items()),
        "renamed_input": content_hash([rewritten, other]),
    }


def identity() -> dict:
    return {
        "driver": content_hash(Path(__file__).read_text()),
        "rename": content_hash(Path(notation.__file__).read_text()),
        "floor": content_hash(Path(frontier.__file__).read_text()),
        "inference": controls.identity(),
        "predictor": decision.identity(),
    }


def run(root: Path, models: Path, packets: list[Path]) -> dict:
    """Bind each graph to the correct input and decision before comparing."""
    if root.resolve().is_relative_to(
        models.resolve()
    ) or models.resolve().is_relative_to(root.resolve()):
        raise ValueError("Choose a separate directory for the diagnostic")
    plan = cohort.manifest(root, packets)
    bank = sealed_read(models / "manifest.json")
    if set(plan) != set(bank["tasks"]) or not bank["training_only"]:
        raise ValueError("Need the same training suite")
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"inputs": plan, "models": bank["artifact_sha256"]}, code)
        data = {}
        for path in sorted(packets):
            item = bank["tasks"][path.name]
            key = item["public"]
            text, rows = release.packet(path)
            if content_hash([text, rows]) != key or plan[path.name]["public"] != key:
                raise ValueError("Unmatched packet for the notation study")
            saved, roster = decision.load(models / key, item["decision"])
            if saved["public"] != key or saved["order"] != item["order"]:
                raise ValueError("Changed model recommendation")
            model = roster[saved["order"][0]]
            data[path.name] = locks.stage(
                root, key, pin, partial(compare, text, rows, model)
            )
        if code != identity() or cohort.manifest(root, packets) != plan:
            raise ValueError("Changed program or inputs")
        columns = list(next(iter(data.values())))
        sheets.write(
            root / "NOTATION.csv",
            "variant " + " ".join(sorted(columns)),
            [[k, *(d[x] for x in sorted(columns))] for k, d in data.items()],
        )
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "tasks": len(data),
                "data": content_hash(data),
                "refits": 0,
                **{
                    k: sum(d[k] is True for d in data.values())
                    for k in ("same_projection", "same_graph_paths", "same_floors")
                },
                "unavailable_graphs": sum(
                    d["same_graph_paths"] is None for d in data.values()
                ),
                **{
                    k: sum(d[k] for d in data.values())
                    for k in ("decisions", "same_decisions")
                },
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("packets", type=Path, nargs="+")
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
