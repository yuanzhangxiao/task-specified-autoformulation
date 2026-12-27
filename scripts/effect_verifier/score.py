"""Join fixed automatic decisions with external judgments only after assessment."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.mechanism_effects import evidence
from scripts.mechanism_scope import external, paired

from . import contract, metrics, panel, reader, study

READING = "e2dfe8332bf744d7630160b2c013e4b78fa5b22c7fd2f5d0a70b6b97a3790b2d"
ANSWER = "62c3752967e39a0d3f9b81a84c05c2097afef4c73551e6235076d1ba412dd987"


def compare_panels(items, left, right):
    """A fitted restart of a previous graph does not count as a fresh structure."""
    if not left.keys() == right.keys() == items.keys():
        raise ValueError("Panel systems differ")
    for k, task in items.items():
        fits = task["models"]
        if set(left[k].values()) & set(right[k].values()):
            raise ValueError("Repeated equation identity")
        old = {fits[s]["signature"] for s in left[k]}
        new = {fits[s]["signature"] for s in right[k]}
        if old & new or len(new) != len(right[k]):
            raise ValueError("Repeated structure")


def join(base: Path, folder: Path, reference: Path, items: dict, sample: str):
    pin = evidence.pins()["review"]
    initial = ids.read(reference / "private/equations/initial.json", pin)
    roster, _, _ = paired.index(base / study.SCOPE / "review", paired.ORIGINAL)
    grades = external.records(initial, roster, READING)
    block = ids.read(folder / "supplement.json", sample)
    grouping = ids.read(folder / "sampling.json", block["sampling"])
    if (
        grouping["source"] != ids.sha(Path(panel.__file__))
        or grouping["original"] != paired.ORIGINAL
    ):
        raise ValueError("Unregistered sampling")
    later, _, _ = paired.index(folder / "review", block["index"])
    if any(block[k] != later[k] for k in ("equations", "curves")):
        raise ValueError("Different supplemental evidence")
    old, new = roster["tasks"], later["tasks"]
    compare_panels(items, old, new)
    groups = grouping["groups"]
    for k, record in items.items():
        rows = {s: (r["signature"], r["loss"]) for s, r in record["models"].items()}
        if groups[k] != panel.sample(rows, set(old[k])) or set(groups[k]) != set(
            new[k]
        ):
            raise ValueError("Different sample of structures")
    return old, grades, new, groups


def assess(base: Path, folder: Path, reference: Path, assessment: str, sample: str):
    items, reading, votes = study.restore(folder, assessment)
    old, grades, new, groups = join(base, folder, reference, items, sample)
    primaries = {(k, t) for k, v in items.items() for t in (v["original"],)}
    preliminary = metrics.review(items, old, grades)
    methods = metrics.summarize(items)
    binding = ids.read(reference / "private/answers.json", ANSWER)
    trial = ids.read(reference / "prompts.json", reader.CONTROL)
    wording = metrics.controls(reading["controls"], trial["rows"], binding["labels"])
    examined = {}
    for k, record in items.items():
        examined[k] = {}
        for s in record["models"]:
            if s not in old[k] and s not in new[k]:
                continue
            kind = "initial" if s in old[k] else groups[k][s]
            examined[k][s] = {
                "group": kind,
                "selected": (k, s) in primaries,
                "review": grades[k, old[k][s]] if s in old[k] else None,
            }
    sample_table = {
        name: metrics.total(
            items[k]["models"][s]
            for k, g in groups.items()
            for s, value in g.items()
            if value == name
        )
        for name in ("loss", "hash")
    }
    acts = metrics.changes_of_support(items)
    readings = {
        name: {
            "count": sum(len(r["checks"]) for r in arm.values()),
            "covered": sum(r["coverage"]["cited_all_bullets"] for r in arm.values()),
            "grounds": dict(
                Counter(c["kind"] for r in arm.values() for c in r["checks"])
            ),
            "issues": {k: r["issues"] for k, r in arm.items() if r["issues"]},
        }
        for name, arm in reading["arms"].items()
    }
    requests = votes["receipts"]
    usage = {
        "requests": len(requests),
        "tokens": sum(r["tokens"] for r in requests.values()),
        "seconds": sum(r["seconds"] for r in requests.values()),
        "status": dict(
            Counter(v["status"] for r in votes["rows"] for v in r["ballots"])
        ),
    }
    return {
        "assessment": assessment,
        "sample": sample,
        "reading": READING,
        "controlled": ANSWER,
        "review": evidence.pins()["review"],
        "evaluator": ids.sha(Path(__file__)),
        "metrics": ids.sha(Path(metrics.__file__)),
        "contract": ids.sha(Path(contract.__file__)),
        "usage": usage,
        "arm": readings,
        "stats": methods,
        "panel": preliminary,
        "supplement": sample_table,
        "roster": examined,
        "controls": wording,
        "changed": acts,
    }


def report(**kwargs):
    payload = assess(**kwargs)
    return ids.write(kwargs["folder"] / "score.json", payload)[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "folder", "reference"):
        cli.add_argument(name, type=Path)
    cli.add_argument("assessment")
    cli.add_argument("sample")
    print(report(**vars(cli.parse_args())))
