"""Descriptive panel omissions using only the pinned archive. Negative favors change."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from collections.abc import Iterator
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from . import verify_export


def extremes(panel: dict[str, tuple[float, float]], omit: int) -> dict:
    """Hold predictions fixed and enumerate omissions of zero, one or two panels."""
    if omit not in (0, 1, 2) or omit >= len(panel):
        raise ValueError("Omission count outside the supported range")
    if any(not isfinite(x) or x < 0 for row in panel.values() for x in row):
        raise ValueError("Missing or invalid panel loss")
    changes, ratios = [], []
    for removed in combinations(sorted(panel), omit):
        keep = [row for key, row in panel.items() if key not in removed]
        left = fmean(r[0] for r in keep)
        delta = fmean(b - a for a, b in keep)
        changes.append((delta, removed))
        if left > 0:
            ratios.append((delta / left, removed))
    # Absolute loss differences are additive. Check the enumeration against
    # the sharp bounds obtained by sorting contribution differences once.
    ordered = sorted(b - a for a, b in panel.values())
    bounds = fmean(ordered[: len(panel) - omit]), fmean(ordered[omit:])
    if (min(changes)[0], max(changes)[0]) != bounds:
        raise ValueError("Omissions disagree with the additive bounds")
    defined = len(ratios) == len(changes)
    return {
        "panels": len(panel),
        "omitted": omit,
        "subsets": len(changes),
        "strictly_lower": sum(d < 0 for d, _ in changes),
        "equal": sum(d == 0 for d, _ in changes),
        "strictly_higher": sum(d > 0 for d, _ in changes),
        "min_delta": min(changes)[0],
        "max_delta": max(changes)[0],
        "relative_defined": len(ratios),
        "min_relative_delta": min(ratios)[0] if defined else None,
        "max_relative_delta": max(ratios)[0] if defined else None,
        "removed_at_max_relative_delta": json.dumps(max(ratios)[1])
        if defined
        else None,
    }


def analyze(path: Path, pins: dict) -> Iterator[dict]:
    """Cross-check the exported paired panels against the per-presentation table."""
    verify_export.verify(path, pins)
    base = defaultdict(lambda: defaultdict(list))
    comparisons = defaultdict(dict)
    with ZipFile(path) as archive:
        m = json.loads(archive.read("manifest.json"))
        for row in verify_export.rows(archive, "presentations", m):
            base[row["split"], row["policy"]][row["panel"]].append(float(row["mean"]))
        for row in verify_export.rows(archive, "by_panel", m):
            split = row["split"]
            pair = split, row["reference"], row["alternative"]
            key = row["panel"]
            values = (float(row["left"]), float(row["right"]))
            if key in comparisons[pair] or any(
                not base[split, arm].get(key) or value != fmean(base[split, arm][key])
                for arm, value in zip(pair[1:], values, strict=True)
            ):
                raise ValueError("Wrong paired panel")
            comparisons[pair][key] = values
    for (part, a, b), panel in comparisons.items():
        if not panel.keys() == base[part, a].keys() == base[part, b].keys():
            raise ValueError("Incomplete panel list")
        for count in range(min(3, len(panel))):
            yield {
                "split": part,
                "reference": a,
                "alternative": b,
                **extremes(panel, count),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pins", type=Path, default=verify_export.PINS)
    args = parser.parse_args()
    output = list(analyze(args.archive, json.loads(args.pins.read_text())))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)
