"""Study local effects transmitted through hidden coordinates in fixed ODEs.

Post-selection diagnostic. No statements, grades, validation records or physical
labels are read by the interval calculation.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

from scripts.feedback_paths import graph
from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import study

from . import paired, reading, refit


def limits(row: dict):
    if row.get("relation", "rate") != "rate":
        raise ValueError("An algebraic observation is not a rate")
    a, b = row["min"], row["max"]
    if not math.isfinite(a) or not math.isfinite(b) or a > b:
        raise ValueError("Invalid derivative range")
    return Fraction(a), Fraction(b)


def outward(value: Fraction, lower: bool):
    """Round only at serialization, with enclosures for the stored samples."""
    result = float(value)
    if (lower and result > value) or (not lower and result < value):
        result = math.nextafter(result, -math.inf if lower else math.inf)
    if not math.isfinite(result):
        raise ValueError("Nonfinite display range")
    return result


def indirect(y: str, z: tuple[str, ...], declared: set, edges: list[dict]) -> dict:
    """Bound the diagonal of the cross block product J_yz J_zy."""
    slopes = {(e["source"], e["target"]): limits(e) for e in edges}
    if slopes.keys() != declared or len(slopes) != len(edges):
        raise ValueError("Incomplete or repeated graph derivative")
    if y in z or len(z) != len(set(z)):
        raise ValueError("Hidden and measured coordinates must be distinct")
    low = high = Fraction(0)
    paths = []
    for state in z:
        first = slopes.get((y, state))
        last = slopes.get((state, y))
        if first is None or last is None:
            continue
        values = [a * b for a in first for b in last]
        low += min(values)
        high += max(values)
        paths.append(
            {
                "via": state,
                "incoming": list(map(float, first)),
                "outgoing": list(map(float, last)),
            }
        )
    direction = "mixed_or_zero"
    if not paths:
        direction = "no_two_edge_return"
    elif high < 0:
        direction = "weakening"
    elif low > 0:
        direction = "reinforcing"
    return {
        "lower": outward(low, True),
        "upper": outward(high, False),
        "direction": direction,
        "paths": paths,
    }


def run(base: Path, root: Path):
    """Use the entire original anonymous panel, whatever the task name."""
    cohort = paired.index(root / "review", paired.ORIGINAL)[0]
    cases = study.enroll(base, base / reading.SOURCES, reading.PUBLIC_NOMINATIONS)
    fits = study.load_fits(root, cases, refit.MATCHED, reading.PUBLIC_NOMINATIONS)
    if cohort["tasks"].keys() != cases.keys():
        raise ValueError("Incomplete training panel")
    result = {}
    counts = Counter()
    for k, case in sorted(cases.items()):
        book = case.records | fits[k][1]
        result[k] = {}
        for slot, opaque in sorted(cohort["tasks"][k].items()):
            r = book[slot]
            if r["result"]["issues"]:
                raise ValueError("Invalid training record")
            if "model" not in r["option"]:
                if "readout" not in r["option"]:
                    raise ValueError("Unknown model class")
                entry = {"status": "algebraic_readout"}
            else:
                m = graph.restore(case.brief, r["option"]["model"])
                signals = {
                    y: indirect(y, m.z, m.edges, r["result"]["edges"])
                    for y in case.brief.y
                }
                entry = {"status": "evaluated", "targets": signals}
                counts.update(v["direction"] for v in signals.values())
            result[k][opaque] = entry
    return ids.write(
        root / "return_effect.json",
        {
            "training": refit.MATCHED,
            "panel": paired.ORIGINAL,
            "source": ids.sha(Path(__file__)),
            "counts": dict(counts),
            "tasks": result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    out = run(args.base, args.root)
    print(out["counts"])
    print(out[ids.DIGEST])
