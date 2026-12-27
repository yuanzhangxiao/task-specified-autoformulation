"""Compare fixed equations with a separate review after both training choices lock."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import ledger, paired

READERS = ("strict", "previous", *ledger.MODES)


def records(report: dict, roster: dict, reading: str, previous: str | None = None):
    """Reject a review of different equations or different public requirements."""
    if (
        report["reading"] != reading
        or report["source"] != roster["equations"]
        or report["curves"] != roster["curves"]
        or report["previous"] != previous
    ):
        raise ValueError("Different reading, reviewer sequence or equation exports")
    grades = {}
    for k, answers in report["tasks"].items():
        if k not in roster["tasks"]:
            raise ValueError("Unknown public task")
        tags = set(roster["tasks"][k].values())
        for tag, grade in answers.items():
            if tag not in tags or not (
                grade["verdict"] and grade["reason"] and grade["units"]
            ):
                raise ValueError("Unmatched or empty reviewer judgment")
            grades[k, tag] = grade
    if not grades:
        raise ValueError("No reviewed models")
    return grades


def bind(systems: list[dict], refs: dict, *, initial: bool) -> None:
    """Match the entire sealed panel, including controls and unused challenges."""
    roster = {
        (s["key"], tag): item
        for s in systems
        for tag, item in s["initial_review"].items()
        if item["initial"] == initial
    }
    if refs.keys() != roster.keys():
        raise ValueError("Missing or unexpected blind judgment")
    for key, result in refs.items():
        roster[key]["reference"] = result


def summarize(systems: list[dict]):
    """Count endorsements within independent categories on the original panel."""
    initial = [r for s in systems for r in s["initial_review"].values() if r["initial"]]
    if not initial:
        raise ValueError("Empty comparison")
    strata = sorted({r["reference"]["verdict"] for r in initial})
    rows = {}
    for level in strata:
        group = [r for r in initial if r["reference"]["verdict"] == level]
        rows[level] = {
            "n": len(group),
            **{m: sum(r[m]["supported"] for r in group) for m in READERS},
        }
    by_policy = {}
    for s in systems:
        r = s["initial_review"]
        for k, trial in s["trials"].items():
            label = trial["label"]
            if label in r and k != r[label]["slot"]:
                raise ValueError("Anonymous identifier points at a different fit")
            trial["review"] = (
                r[label]["reference"]
                if label in r
                else {
                    "verdict": "unreviewed",
                    "reason": "The alternative was outside the blinded panel.",
                }
            )
        for tag, result in s["table"].items():
            if not tag.endswith("/primary"):
                continue
            name = tag.removesuffix("/primary")
            trial = s["trials"][result["key"]]
            if trial["label"] not in r:
                raise ValueError("Primary choice not independently graded")
            by_policy.setdefault(name, Counter())[trial["review"]["verdict"]] += 1
    if not by_policy or any(
        sum(v.values()) != len(systems) for v in by_policy.values()
    ):
        raise ValueError("Different coverage across policies")
    return {
        "levels": strata,
        "n": len(initial),
        "summary": rows,
        "selected": {k: dict(v) for k, v in by_policy.items()},
    }


def join(
    systems, studies, external: Path, reading: str, seal: str, supplement: str | None
):
    """Supplementary judgments can only add previously unseen equations."""
    root = external / "private/equations"
    roster, _, _ = paired.index(studies[0].src.folder / "review", paired.ORIGINAL)
    original = ids.read(root / "initial.json", seal)
    first = records(original, roster, reading)
    bind(systems, first, initial=True)
    extra = {}
    if supplement is not None:
        review = ids.read(root / "supplement-001.json", supplement)
        if review["protocol"] != original["protocol"]:
            raise ValueError("Changed independent rubric")
        exports = [
            paired.index(s.src.folder / "followup", s.pairs["followup"])[0]
            for s in studies
        ]
        source = next((e for e in exports if e["equations"] == review["source"]), None)
        if source is None:
            raise ValueError("No sealed supplemental panel")
        extra = records(review, source, reading, seal)
    bind(systems, extra, initial=False)
    return summarize(systems) | {"seal": seal, "supplement": supplement}
