"""Release an anonymous, disjoint, training-only comparison to the reviewer."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.mechanism_effects import cohort, evidence
from scripts.mechanism_scope import paired, review

PLAN = ids.PROJECT / "docs/PHASE_C_EFFECT_VERIFIER_PLAN.md"


def sample(records: dict[str, tuple[str, float]], excluded: set[str]) -> dict[str, str]:
    """Pick two loss leaders and a prespecified hash sample from other structures."""
    if not excluded <= records.keys():
        raise ValueError("Review roster mismatch")
    blocked = {records[slot][0] for slot in excluded}
    leaders = {}
    for slot, (signature, loss) in records.items():
        if not signature or not math.isfinite(loss) or loss < 0:
            raise ValueError("Invalid eligible fit")
        if slot != "parent" and signature not in blocked:
            leaders[signature] = min(leaders.get(signature, (loss, slot)), (loss, slot))
    first = sorted(leaders, key=leaders.get)[:2]
    extra = sorted(
        leaders.keys() - set(first),
        key=lambda s: (ids.content_hash(["unused-signatures-v1", s]), s),
    )[:2]
    return {leaders[k][1]: "loss" for k in first} | {
        leaders[k][1]: "hash" for k in extra
    }


def release(base: Path, original: Path, effects: Path, root: Path, reverse=False):
    """Keep names and sampling strata out of the two public review files."""
    roster = cohort.load(base, original)
    seal = evidence.pins()["all"]
    results = cohort.read(effects / "study", seal, roster)
    first, _, _ = paired.index(original / "review", paired.ORIGINAL)
    groups, items, schedules = {}, {}, {}
    for k in sorted(roster, reverse=reverse):
        g = roster[k]
        selection = sample(
            {
                n: (v["signature"], g.old["models"][n]["process"]["loss"])
                for n, v in results[k].items()
            },
            set(first["tasks"][k]),
        )
        groups[k] = selection
        items[k] = (
            g.case.brief,
            g.old
            | {
                "choices": {n: {"key": n} for n in selection},
                "records": g.fits,
            },
        )
        schedules[k] = [
            {q: frame[q] for q in ("trajectory_id", "time", "inputs", "auxiliaries")}
            for frame in g.case.rows
        ]
    study = ids.write(
        root / "sampling.json",
        {
            "source": ids.sha(Path(__file__)),
            "plan": ids.sha(PLAN),
            "original": paired.ORIGINAL,
            "cohort": seal,
            "groups": groups,
        },
    )
    dest = root / "review"
    docs, curves, index = review.anonymize(next(iter(roster.values())).src, dest, items)
    book, _, _ = paired.index(dest, index)
    for k, labels in book["tasks"].items():
        if (
            labels.keys() != groups[k].keys()
            or len(set(labels.values())) != len(labels)
            or set(labels.values()).intersection(first["tasks"][k].values())
        ):
            raise ValueError("Repeated or missing anonymous identity")
    inputs = ids.write(dest / "schedules.json", {"tasks": schedules, "equations": docs})
    return ids.write(
        root / "supplement.json",
        {
            "index": index,
            "equations": docs,
            "curves": curves,
            "schedules": inputs[ids.DIGEST],
            "sampling": study[ids.DIGEST],
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("base", "original", "effects", "root"):
        cli.add_argument(flag, type=Path)
    cli.add_argument("--reverse", action="store_true")
    print(release(**vars(cli.parse_args())))
