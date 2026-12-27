"""Assess two-sided obligation reading against fixed, independently written pairs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import previous, questions, reading, wording

OLD_CONTROLS = "bdfd08616827169534b92522296488f1e65f4ad0656f179eb11dcd6bc8de6dc7"
METHODS = ("original", "omission", "scoped")


def binary(label: str) -> str:
    """Both silence and prohibition negate necessity. Only the new reader tests bans."""
    level = wording.role(label)
    if level == "undecided":
        return "unclear"
    return "required" if level == "required" else "allowed"


def comparable(cases: list[dict], old: dict) -> dict:
    """Compare the same property with the same two endpoints in all three readers."""
    rows = []
    supported = [r for r in cases if previous.supported(questions.Probe(**r["probe"]))]
    if (
        not supported
        or {r["id"] for r in supported} != old.keys()
        or len(supported) != len(old)
    ):
        raise ValueError("Earlier predictions do not match the eligible questions")
    for row in supported:
        observed = old[row["id"]]
        if observed.keys() != previous.MODES.keys() or any(
            k not in {"required", "allowed", "unclear"} for k in observed.values()
        ):
            raise ValueError("Missing comparison verdict")
        rows.append(
            {
                "id": row["id"],
                "truth": binary(row["reference"]),
                **observed,
                "scoped": binary(row["read"]),
            }
        )
    report = {}
    for name in METHODS:
        report[name] = {
            "correct": sum(r[name] == r["truth"] for r in rows),
            "overreach": sum(
                r[name] == "required" and r["truth"] == "allowed" for r in rows
            ),
            "omission": sum(
                r[name] == "allowed" and r["truth"] == "required" for r in rows
            ),
            "unclear": sum(r[name] == "unclear" for r in rows),
            "corrected": sum(r["scoped"] == r["truth"] != r[name] for r in rows),
            "lost": sum(r[name] == r["truth"] != r["scoped"] for r in rows),
        }
    return {
        "n": len(rows),
        "positives": sum(r["truth"] == "required" for r in rows),
        "results": report,
        "rows": rows,
    }


def tally(book: dict):
    """Charge distinct physical requests, not nominal seeds across identical prompts."""
    return {
        "calls": len(book),
        "tokens": sum(r["tokens"] for r in book.values()),
        "seconds": sum(r["seconds"] for r in book.values()),
    }


def activity(rows, receipts):
    all_used = set()
    tables = {}
    for name in sorted({r["panel"] for r in rows}):
        part = [r for r in rows if r["panel"] == name]
        requests = {b["request"] for r in part for b in r["ballots"]}
        all_used.update(requests)
        tables[name] = {
            "n": len(part),
            "votes": dict(Counter(v for r in part for v in r["votes"])),
            "decisions": dict(Counter(r["status"] for r in part)),
            "unanimous": sum(len(set(r["votes"])) == 1 for r in part),
            **tally({k: receipts[k] for k in sorted(requests)}),
        }
    if all_used != receipts.keys():
        raise ValueError("Unlinked calls")
    return tables


def locked(folder: Path, pin: str):
    """Require the prediction lock and complete reverse pass before checking any key."""
    pred = ids.read(folder / "predictions/manifest.json", pin)
    ids.read(
        folder / "predictions/replay.json",
        ids.content_hash({"lock": pred["lock"], "predictions": pin}),
    )
    decisions = ids.read(folder / "lock.json", pred["lock"])
    selected = ids.read(folder / "selected/manifest.json", decisions["selection"])
    plan = ids.read(folder / "selected/plan.json", selected["plan"])
    checklist = ids.read(folder / "obligations.json", plan["public"])
    return ids.read(folder / "scope.json", checklist["scope"])


def run(folder: Path, external: Path, predictions: str, earlier: str, key: str):
    book = locked(folder, predictions)
    old = ids.read(folder / "previous.json", earlier)
    if old["prompts"] != book["external"]:
        raise ValueError("Changed comparison panel")
    source = ids.read(external / "prompts.json", book["external"])
    checks = [r for r in book["rows"] if r["panel"] != "public"]
    for q, r in zip(reading.checks(source["rows"]), checks, strict=True):
        outcome = questions.consensus(q.statement, r["ballots"])
        if any(r[k] != v for k, v in (asdict(q) | outcome).items()):
            raise ValueError("Question or vote changed")
    prior = ids.read(folder.parent / reading.SOURCES / "entailment.json", OLD_CONTROLS)
    labels = ids.read(external / "private/answers.json", key)
    panel = wording.blind(
        [r for r in checks if r["panel"] == "blind"], labels["labels"]
    )
    return ids.write(
        folder / "wording.json",
        {
            "predictions": predictions,
            "scope": book[ids.DIGEST],
            "earlier": earlier,
            "key": key,
            "blind": panel,
            "comparison": comparable(panel["rows"], old["answers"]),
            "prior": wording.old_controls(book, prior),
            "activity": activity(book["rows"], book["receipts"]),
            "usage": tally(book["receipts"]),
            "previous_usage": tally(old["receipts"]),
            "scripts": [ids.sha(Path(m)) for m in (__file__, wording.__file__)],
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("external", type=Path)
    cli.add_argument("predictions")
    cli.add_argument("earlier")
    cli.add_argument("key")
    args = cli.parse_args()
    data = run(args.folder, args.external, args.predictions, args.earlier, args.key)
    print(data[ids.DIGEST])
    print(data["blind"]["results"])
    print(data["comparison"]["results"])
    print([arm["results"] for arm in data["prior"].values()])
