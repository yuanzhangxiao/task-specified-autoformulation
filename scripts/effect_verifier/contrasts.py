"""Quantify the cost of substituting one mathematical question for another."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import study, sweep


def count(group):
    """Use query as the unit, retaining repetitions and counting unique structures."""
    records = list(group)
    grid = Counter((k, t) for k, t, _, _ in records)
    questions = defaultdict(list)
    outputs = defaultdict(Counter)
    changes = Counter()
    for k, t, signature, g in records:
        for code, row in g["questions"].items():
            a, b, kind = code.split("/")
            graph, actual = row["routes"]["status"], row["effects"]["status"]
            changes[graph, actual] += 1
            questions[kind].append(
                (k, t, signature, graph, actual, row["effects"]["basis"])
            )
            if a.startswith("u") and actual == "consistent" and kind == "opposition":
                outcomes = g["questions"][f"{a}/{b}/adaptation"]
                outputs["opposition_to_recovery"][outcomes["effects"]["status"]] += 1
            if not a.startswith("u") or graph != "consistent":
                continue
            for sign, level in (
                ("positive", "higher_level"),
                ("negative", "lower_level"),
            ):
                if kind in {sign + "_path", sign + "_relay"}:
                    outcome = g["questions"][f"{a}/{b}/{level}"]["effects"]["status"]
                    outputs[kind + "_to_level"][outcome] += 1
        for pair in g["pairs"]:
            if "free" in pair["directions"]:
                r = pair["directions"]
                outputs["controlled_to_free"][r["via"] + "_" + r["free"]] += 1
    result = {}
    for kind, rows in sorted(questions.items()):
        yes = [r for r in rows if r[3] == "consistent"]
        opposite = [r for r in yes if r[4] == "conflict"]
        result[kind] = {
            "n": len(rows),
            "from_support": dict(Counter(r[4] for r in yes)),
            "to_support": dict(Counter(r[3] for r in rows if r[4] == "consistent")),
            "new_opposites": {
                "pairs": len(opposite),
                "realizations": len({(x[0], x[1]) for x in opposite}),
                "structures": len({(x[0], x[2]) for x in opposite}),
                "systems": len({x[0] for x in opposite}),
            },
            "basis": dict(Counter(r[5] for r in rows)),
        }
    if any(n != 1 for n in grid.values()):
        raise ValueError("Repeated fit")
    return {
        "fits": len(grid),
        "structures": len({(k, signature) for k, t, signature, d in records}),
        "questions": sum(changes.values()),
        "transitions": {f"{a}_{b}": c for (a, b), c in changes.items()},
        "changed": sum(c for (a, b), c in changes.items() if a != b),
        "properties": result,
        "cross_checks": {k: dict(v) for k, v in outputs.items()},
    }


def collect(items, hypothetical):
    """Cross-check every primary positive test against the independent queries."""
    groups = defaultdict(list)
    for key, task in sorted(items.items()):
        decision = task["selection"]["effects"]
        for slot, r in sorted(task["models"].items()):
            row = hypothetical[key][slot]
            for method in ("routes", "effects", "analytic"):
                for clause in r["cases"][method]["checks"][1:]:
                    code = "/".join(clause[a] for a in ("source", "target", "kind"))
                    source = row["questions"][code][method]
                    if any(
                        clause["positive"][a] != source[a] for a in ("basis", "status")
                    ):
                        raise ValueError("Same mathematical question changed")
            ref = (key, slot, r["signature"], row)
            groups["all"].append(ref)
            if slot in decision["qualified"]:
                groups["pool"].append(ref)
            if slot in decision["band"]:
                groups["near"].append(ref)
            if slot == task["original"]:
                groups["original"].append(ref)
    return {k: count(v) for k, v in groups.items()}


def run(folder, assessment, manifest):
    items = study.restore(folder, assessment)[0]
    answers = sweep.read(folder, assessment, manifest, items)
    output = collect(items, answers)
    return ids.write(
        folder / "sweep" / "score.json",
        {
            "source": ids.sha(Path(__file__)),
            "assessment": assessment,
            "manifest": manifest,
            "counts": output,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("assessment")
    cli.add_argument("manifest")
    print(run(**vars(cli.parse_args())))
