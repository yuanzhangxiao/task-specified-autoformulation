"""Score the two prospectively specified contrasts and descriptive diagnostics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage
from scripts.probabilistic_assessment import study

from . import metrics, records, systems


def classification(rows: list[dict]) -> dict:
    """Cases with a three-way forecast, excluding an old weight when withheld."""
    result = {}
    for key in metrics.METHODS:
        group = [r for r in rows if r["brier_" + key] is not None]
        if group:
            result[key] = {
                "n": len(group),
                "brier": float(np.mean([r["brier_" + key] for r in group])),
                "decisive": sum(r["top_" + key] for r in group),
                "wrong_decisive": sum(r["wrong_" + key] for r in group),
            }
    return result


def reliability(rows: list[dict], truth: str, field: str) -> dict:
    group = [r for r in rows if r[field] is not None]
    return metrics.binary(
        [r[field] for r in group], [r["true_" + truth] for r in group]
    )


def intervals(rows: list[dict], field: str, actual: str) -> dict:
    counts = Counter()
    for r in rows:
        key = r[field + "_evidence"]
        if key is None:
            counts["unsupported"] += 1
            continue
        counts[key] += 1
        counts["n"] += 1
        counts["covered"] += int(r[field + "_covered"])
        counts["wrong_above"] += int(key == "above" and not r[actual])
        counts["wrong_below"] += int(key == "at_or_below" and r[actual])
    return dict(counts)


def profile(rows: list[dict]) -> dict:
    """Summarize system-level performance with every denominator exposed."""
    complete = [r for r in rows if r["both"]]
    unresolved = [r for r in complete if r["depth"] == 0]
    joint = [r for r in rows if r["joint_covered"] is not None]
    return {
        "n": len(rows),
        "both": len(complete),
        "blocks": len({r["block"] for r in rows}),
        "unavailable": sum(not r["x_count"] and not r["z_count"] for r in rows),
        "warnings": dict(Counter(x for r in rows for x in r["flags"].split("|") if x)),
        "actions": {
            c: dict(Counter(r["survive"] for r in rows if r["class"] == c))
            for c in "NCH"
        },
        "wrong_exclusions": sum(r["wrong_exclusion"] for r in rows),
        "classes": classification(complete),
        "binary": {k: reliability(rows, k, "p_" + k) for k in records.BINARY},
        "unresolved": {
            k: reliability(unresolved, "effect", k)
            for k in (
                "p_effect",
                "previous_effect",
                "spherical_effect",
                "historical_effect",
                "with_training_effect",
            )
        },
        "three_way_effect": reliability(complete, "effect", "p_effect"),
        "intervals": {
            "n": len(joint),
            "joint": sum(r["joint_covered"] for r in joint),
            "material": intervals(rows, "max", "true_material"),
            "material_history": intervals(rows, "z", "true_material_history"),
        },
        "width": {
            k: float(np.median([r["high_" + k] - r["low_" + k] for r in complete]))
            for k in records.BINARY
        }
        if complete
        else {},
    }


def summary(rows: list[dict]) -> dict:
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("One decision per system required")
    if any(r["both"] and r["brier_central"] is None for r in rows):
        raise ValueError("Numerical failure. Do not silently change denominators")
    methods = ("previous", "spherical")
    return {
        "primary": {m: metrics.contrast(rows, m) for m in methods},
        "all": profile(rows),
        "previous_domain": profile([r for r in rows if r["old_available"]]),
        "both": profile([r for r in rows if r["both"]]),
        "groups": {
            field: {
                key: profile([r for r in rows if r[field] == key])
                for key in sorted({r[field] for r in rows})
            }
            for field in ("regime", "family", "class", "survive")
        },
        "statements": {
            key: dict(Counter(r[key] for r in rows))
            for key in rows[0]
            if key.startswith("claim_")
        },
    }


def table(path: Path, rows: list[dict]) -> str:
    """Deterministic flat companion to the signed score report."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=sorted(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue().encode("utf8")
    reference = hashlib.sha256(data).hexdigest()
    if path.is_symlink():
        raise ValueError("Linked score table")
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    if ids.sha(path) != reference:
        raise ValueError("Conflicting score table")
    return reference


def run(folder: Path, root: Path, output: Path, receipt: str) -> dict:
    rows = records.load(folder, root, receipt)
    code = [
        __file__,
        records.__file__,
        metrics.__file__,
        systems.__file__,
        study.__file__,
        storage.__file__,
        ids.__file__,
    ]
    with _lock(output):
        pin = locks.pin(
            output,
            {"receipt": receipt, "seed": metrics.SEED, "draws": metrics.DRAWS},
            {Path(p).name: ids.sha(Path(p)) for p in code},
        )
        result = locks.stage(output, "analysis", pin, lambda: summary(rows))
        exported = {
            "cases": table(output / "cases.csv", rows),
            "summary": storage.export(output / "summary.json", result),
            "source": receipt,
        }
        return {
            "commitment": storage.export(output / "score-receipt.json", exported),
            **exported,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "root", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--receipt", required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
