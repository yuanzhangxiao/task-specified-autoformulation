"""Does the same feature fail on a new training event? No model choices here."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.protected_rehearsal import detached

from . import assessment, features, folds, ledger


def _history(parent: dict | None, omitted: list[str]) -> dict:
    """Count a missed group once per fitting event, regardless of failed tests."""
    counts = defaultdict(Counter)
    if parent is None:
        return counts
    prior = parent["report"]
    if set(prior["events"]).intersection(omitted):
        raise ValueError("Scored event was in the fitting data")
    for _, col, kind, failed in features._groups(prior):
        counts[col, kind].update(eligible=1, missed=int(bool(failed)))
    return counts


def classify(parent: dict | None, packet: dict) -> list[dict]:
    """Keep absent measurements and unavailable adapters out of the zero-miss bin."""
    names = packet["rows"]
    prior = _history(parent, names)
    by_arm = {}
    for arm, key in packet["arms"].items():
        report = packet["scores"][key]
        if report["failed"] or set(report["events"]) != set(names):
            raise ValueError("Incomplete forecast")
        by_arm[arm] = {
            (i, j, k): bool(failed) for i, j, k, failed in features._groups(report)
        }
    before = by_arm[assessment.BEFORE]
    if any(c.keys() != before.keys() for c in by_arm.values()):
        raise ValueError("Different observable features")
    result = []
    for (i, j, k), missed in before.items():
        previous = prior[j, k]
        n = previous["missed"]
        if parent is None:
            category = "unavailable"
        elif not previous["eligible"]:
            category = "unmeasured"
        else:
            category = ("none", "once", "repeated")[min(n, 2)]
        result.append(
            {
                "event": names[i],
                "output": packet["targets"][j],
                "kind": k,
                "category": category,
                "eligible": previous["eligible"],
                "misses": n,
                "missed": missed,
                "changed": [arm for arm, s in by_arm.items() if s[i, j, k] != missed],
            }
        )
    return result


def summarize(items: list[dict]) -> dict:
    """One denominator per complete feature, never one per policy or small test."""
    result = defaultdict(Counter)
    for item in items:
        row = result[item["category"]]
        row.update(total=1, missed=int(item["missed"]))
        action = "gained" if item["missed"] else "lost"
        row.update(arm + "_" + action for arm in item["changed"])
    return {key: dict(v) for key, v in result.items()}


def build(root: Path, dest: Path) -> dict:
    """Bind the description to the complete, sealed four-fold assessment."""
    verification, cases = assessment.read(dest / "omitted")
    origins = ledger.openings(dest, root, verification)
    if set(origins) != set(folds.FOLDS):
        raise ValueError("Incomplete omission plan")
    items = []
    for (panel, name), packet in cases.items():
        _, parent, _ = ledger.rows(dest, panel, origins[panel], name, packet)
        meta = {"fold": panel, "task": name, "dataset": packet["group"]}
        items.extend(meta | r for r in classify(parent, packet))
    return sealed_write(
        dest / "results" / "recurrence.json",
        {
            "evidence": verification["artifact_sha256"],
            "source": detached._digest(Path(__file__)),
            "groups": summarize(items),
            "features": items,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "dest"):
        cli.add_argument("--" + key, type=Path, required=True)
    print(build(**vars(cli.parse_args()))["groups"])
