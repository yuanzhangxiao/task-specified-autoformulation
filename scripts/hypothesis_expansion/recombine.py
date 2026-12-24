"""Do two replies complement each other more than the same ideas rearranged?"""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from scipy.optimize import linear_sum_assignment

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import certificate, competition, evidence, matched

METRICS = ("explicit", "distinct", "feasible_distinct")


def feasible_predictions() -> dict:
    """Use every realizable response type in the declared class, independent of Qwen."""
    return {
        str(certificate.pattern(pred)): pred
        for _, _, _, pred in certificate.menu()
        if pred["doubling"] is not None
    }


def marks(a: dict, b: dict, envelope: dict) -> tuple[bool, bool, bool]:
    """Use only the three original statements for both sides."""
    pair = {"A": a, "B": b}
    return (
        evidence.compare(a, b),
        evidence.classify(pair, matched.PRED)["status"] == "distinct",
        evidence.classify(pair, envelope)["status"] == "distinct",
    )


def compare_group(group: list, envelope: dict) -> dict:
    """Compare the observed pairs with every possible pairing in one stratum."""
    n = len(group)
    if (
        not n
        or len({(r["mode"], r["role"], r["arm"]) for r in group}) != 1
        or len({r["seed"] for r in group}) != n
        or any(set(r["pair"]) != {"A", "B"} for r in group)
    ):
        raise ValueError("Need complete blocks of different seeds in one condition")
    rows = sorted(group, key=lambda r: r["seed"])
    edges = [
        [marks(s["pair"]["A"], t["pair"]["B"], envelope) for t in rows] for s in rows
    ]
    metrics = {}
    for k, label in enumerate(METRICS):
        scores = [[int(v[k]) for v in row] for row in edges]
        # Require a permutation, so no second slot can be used more than once.
        first, second = linear_sum_assignment(scores, maximize=True)
        observed = sum(v[i] for i, v in enumerate(scores))
        metrics[label] = {
            "observed": observed,
            "edges": sum(map(sum, scores)),
            "optimal_pairs": [
                [rows[i]["seed"], rows[j]["seed"]]
                for i, j in zip(first, second, strict=True)
                if scores[i][j]
            ],
        }
    return {"seeds": [r["seed"] for r in rows], "metrics": metrics}


def summarize(rows: list, envelope: dict) -> dict:
    """The exact random permutation mean is the sum of all entries divided by n."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["role"], r["mode"]].append(r)
    detail = [
        {"role": role, "mode": mode, **compare_group(group, envelope)}
        for (role, mode), group in sorted(groups.items())
    ]
    counts = {}
    for key in METRICS:
        expected = sum(
            (Fraction(x["metrics"][key]["edges"], len(x["seeds"])) for x in detail),
            Fraction(0),
        )
        counts[key] = {
            "observed": sum(x["metrics"][key]["observed"] for x in detail),
            "random_mean": float(expected),
            "optimal": sum(len(x["metrics"][key]["optimal_pairs"]) for x in detail),
        }
    return {
        "pairs": len(rows),
        "movable": sum(len(x["seeds"]) for x in detail if len(x["seeds"]) > 1),
        "counts": counts,
        "strata": detail,
    }


def compare(trials: list) -> dict:
    """Separate completion effects and the neutral versus competing common panel."""
    complete = defaultdict(set)
    records = set()
    rows = []
    for t in trials:
        if t["prior"]:
            continue
        block = (t["role"], t["mode"], t["seed"])
        key = (*block, t["arm"])
        if t["arm"] not in competition.CONDITIONS or key in records:
            raise ValueError("Unrecognized or repeated row")
        records.add(key)
        if t["pair"].keys() == {"A", "B"}:
            complete[block].add(t["arm"])
            rows.append((block, t))
    envelope = feasible_predictions()
    return {
        scope: {
            arm: summarize(
                [
                    r
                    for block, r in rows
                    if r["arm"] == arm
                    and (scope == "complete" or set(arms) <= complete[block])
                ],
                envelope,
            )
            for arm in arms
        }
        for scope, arms in (
            ("complete", competition.CONDITIONS),
            ("common", ("competing", "two")),
        )
    }


def run(root: Path, pin: str) -> str:
    study = ids.read(root / "matched.json", pin)
    if study["source"] != ids.sha(Path(matched.__file__)):
        raise ValueError("Different pairing rules")
    result = compare(study["rows"])
    with _lock(root):
        return ids.write(
            root / "recombined.json",
            {"matched": pin, "source": ids.sha(Path(__file__)), "results": result},
        )[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("matched")
    args = parser.parse_args()
    print(run(args.root, args.matched))
