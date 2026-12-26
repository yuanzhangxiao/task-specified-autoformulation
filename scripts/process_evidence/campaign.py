"""Cache a public-only reading per bullet, including synthetic contrast checks."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.feedback_paths import public
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker

from . import clauses

PLAN = ids.PROJECT / "docs/PHASE_C_PROCESS_EVIDENCE_PLAN.md"
# Local answer keys never go into provider packets. Each tuple scores one property.
CONTROLS = (
    (
        "shared_loss",
        True,
        "Material remaining in the tray and hidden abrasive are both consumed by "
        "polishing, whose rate depends on the amount of abrasive.",
    ),
    (
        "shared_loss",
        False,
        "Material remaining in the tray is removed at a rate set by a hidden fan "
        "speed. Fan speed also falls due to friction, independently of material "
        "removal.",
    ),
    (
        "shared_loss",
        True,
        "The more solvent is available, the faster material is removed. This very "
        "removal also uses up solvent.",
    ),
    (
        "shared_loss",
        False,
        "The internal gate thickness sets how much material leaves the tray. The "
        "flow does not wear the gate.",
    ),
    (
        "accumulation",
        True,
        "An internal counter integrates the measured material level. The counter "
        "controls the outflow.",
    ),
    (
        "accumulation",
        False,
        "An internal filter varies with time and controls how much material is "
        "deposited.",
    ),
    (
        "accumulation",
        True,
        "An internal charge that accumulates over time opposes the effect of the "
        "applied drive on the amount of material.",
    ),
    (
        "accumulation",
        False,
        "Material accumulates in the measured tray while a hidden shutter varies "
        "in response to the drive.",
    ),
    (
        "adaptation",
        True,
        "After the drive increases, an evolving internal regulator restores the "
        "material level toward its starting value even as the drive remains high.",
    ),
    (
        "adaptation",
        False,
        "The internal regulator permits material to return to its starting value "
        "only after the drive is turned off.",
    ),
    (
        "adaptation",
        True,
        "With the change in drive still in place, a hidden adjustment gradually "
        "brings the amount of material back toward its previous value.",
    ),
    (
        "adaptation",
        False,
        "With the drive held at its new level an internal relay changes the "
        "amount of material until it settles at a new plateau.",
    ),
)
ALIASES = {"u1": "drive", "y1": "material"}


def documents(briefs: dict[str, public.Brief]):
    for code, b in sorted(briefs.items()):
        if code == "controls":
            raise ValueError("Reserved label")
        for line, clause in clauses.statements(b).items():
            yield code, line, b.keys, clause
    for i, (_, _, text) in enumerate(CONTROLS):
        yield "controls", str(i), ALIASES, text


def stage(folder: Path, briefs: dict[str, public.Brief]):
    """Deduplicate identical requests, retaining all public provenance."""
    mapping = {}
    requests = {}
    for code, line, aliases, clause in documents(briefs):
        question = clauses.packet(aliases, clause)
        for seed in clauses.SEEDS:
            call = delivery.request(question, seed, "direct", "process", cap=1024)
            key = worker.digest(call)
            mapping.setdefault(key, []).append([code, line, seed])
            requests[key] = call
    plans = {"public": delivery.plan(list(requests.values()), PLAN)}
    pin = delivery.manifest(
        folder,
        "public",
        plans,
        {
            "requests": mapping,
            "code": {
                p.name: ids.sha(p)
                for p in (Path(__file__), Path(clauses.__file__), Path(public.__file__))
            },
        },
    )
    return pin, mapping, plans


def collect(folder: Path, briefs: dict[str, public.Brief], pin: str) -> str:
    """Require actual provider receipts. Controls are withheld from the merger."""
    expected, mapping, batches = stage(folder, briefs)
    if pin != expected:
        raise ValueError("Changed public campaign")
    replies = delivery.responses(folder, batches)
    ballots = {key: {} for key in (*briefs, "controls")}
    cases = {
        (key, line): (aliases, text) for key, line, aliases, text in documents(briefs)
    }
    for k, records in mapping.items():
        rec = replies[k]
        for code, line, seed in records:
            question = clauses.packet(*cases[code, line])
            ballots[code].setdefault(line, []).append(
                {"seed": seed, "request": k, **clauses.decode(rec, question)}
            )
    reads = {
        code: {
            line: clauses.agree(cases[code, line][1], rs) for line, rs in items.items()
        }
        for code, items in ballots.items()
    }
    controls = reads.pop("controls")
    tests = []
    for i, (kind, expected, _) in enumerate(CONTROLS):
        vote = controls[str(i)]
        affirmative = any(r["kind"] == kind for r in vote["claims"])
        tests.append(
            {
                **vote,
                "test": kind,
                "expected": expected,
                "found": affirmative,
                "unevaluable": len(vote["missing"]) >= 2,
            }
        )
    return ids.write(
        folder / "processes.json",
        {
            "plan": pin,
            "receipts": {k: delivery.cost(v) for k, v in replies.items()},
            "votes": ballots,
            "readings": reads,
            "controls": tests,
        },
    )[ids.DIGEST]


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--collect")
    args = parser.parse_args()
    briefs = public.roster(args.pilot)[1]
    print(
        collect(args.folder, briefs, args.collect)
        if args.collect
        else stage(args.folder, briefs)[0]
    )


if __name__ == "__main__":
    cli()
