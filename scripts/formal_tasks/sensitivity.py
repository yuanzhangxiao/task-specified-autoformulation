"""Compare already committed forecasts after reversing the neutral substitution."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import results
from scripts.graph_release import locks, release
from scripts.protected_rehearsal import replication

from . import assess, neutral, observed


def distances(reference: list, other: list, scales: dict) -> dict:
    """Keep exact equality, normalized discrepancies and practical changes distinct."""
    gaps = []
    for left, right in zip(reference, other, strict=True):
        if left.keys() != right.keys() or left.keys() != scales.keys():
            raise ValueError("Different output keys")
        for k, v in left.items():
            if len(v) != len(right[k]) or scales[k] <= 0:
                raise ValueError("Different grids or invalid scales")
            gaps.append(float(np.max(abs(np.subtract(v, right[k]))) / scales[k]))
    if not gaps or not np.isfinite(gaps).all():
        raise ValueError("Missing or nonfinite outputs")
    return {
        "exact": reference == other,
        "maximum_sd": max(gaps),
        "curves": len(gaps),
        "same_curves": gaps.count(0.0),
    }


def _case(root, out, label, pair, spec, meta, row):
    source, rows = release.packet(root / "compiled" / pair["original"])
    prompt, data, names = neutral.rename(source, rows)
    if (
        release.packet(out / "compiled" / label) != (prompt, data)
        or row["public"] != pair["previous"]
        or spec["public"] != pair["public"]
        or names != pair["names"]
        or content_hash([prompt, data]) != pair["public"]
        or pair["panel"] != row["panel"]
    ):
        raise ValueError("Different training pair or semantic substitution")
    folder = out / "run" / "connected"
    series = assess._curves(folder, spec, meta, [inputs(r) for r in data])
    restored = [{y: values[names[y]] for y in row["scales"]} for values in series]
    stat = observed.stats(rows, restored, row["scales"])
    if abs(stat["nmse"] - meta["mean"]) > 1e-12:
        raise ValueError("Incorrect restored error")
    saved = sealed_read(folder / pair["public"] / "selection.json")
    if saved["artifact_sha256"] != spec["selection"]:
        raise ValueError("Different blinded selection")
    order = spec["order"]
    key = saved["primary"]["choice"] if saved["primary"] else None
    return distances(row["curves"]["final"], restored, row["scales"]) | {
        "same_constructor_choice": row["method"] == order[0],
        "same_revision_key": row["review"]["stages"].get("final", {}).get("id") == key,
        "same_path_status": row["graph"]["paths"] == saved["graph"]["paths"],
        "method": order[0],
        "revision": key,
        "original": row["stats"]["final"]["nmse"],
        "neutral": stat["nmse"],
        "comparison": observed.compare(row["stats"]["final"], stat),
    }


def compare(root: Path, out: Path) -> dict:
    """The paired job receives neither the main decisions nor the prior forecasts."""
    s, cases = assess.read(root)
    pairs = sealed_read(out / "pairs.json")
    folder = out / "run" / "connected"
    replication._collect(folder)
    check = sealed_read(folder / "verified.json")
    roster = sealed_read(folder / "manifest.json")
    if (
        roster["artifact_sha256"] != check["manifest"]
        or pairs["pairs"].keys() != check["tasks"].keys()
        or len(pairs["pairs"]) != len(cases)
        or {p["original"] for p in pairs["pairs"].values()} != cases.keys()
    ):
        raise ValueError("Missing or duplicate pair")
    table = {}
    for key, pair in pairs["pairs"].items():
        k = pair["original"]
        table[k] = _case(
            root, out, key, pair, roster["tasks"][key], check["tasks"][key], cases[k]
        )
    flags = [
        "exact",
        "curves",
        "same_curves",
        "same_path_status",
        "same_constructor_choice",
        "same_revision_key",
    ]
    totals = {k: sum(row[k] for row in table.values()) for k in flags}
    results_by_panel = results.grouped(
        [{k: v[k] for k in ("original", "neutral")} for v in table.values()],
        [cases[k]["panel"] for k in table],
        [("original", "neutral")],
    )
    return sealed_write(
        root / "assessment" / "neutral.json",
        locks.plain(
            {
                "original": s["artifact_sha256"],
                "blinded": check["artifact_sha256"],
                "pairs": pairs["artifact_sha256"],
                "details": table,
                "variants": len(table),
                "mean": check["mean"],
                "grouped": results_by_panel,
                "maximum_sd": max(r["maximum_sd"] for r in table.values()),
                "practical": dict(
                    Counter(r["comparison"]["practical"] for r in table.values())
                ),
                **totals,
            }
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--neutral", type=Path, required=True)
    args = cli.parse_args()
    report = compare(args.root, args.neutral)
    print({k: v for k, v in report.items() if k not in ("details", "grouped")})
