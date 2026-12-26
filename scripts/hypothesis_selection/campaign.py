"""Stage the public interpretation once and recover only verified receipts."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.feedback_paths import public
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker

from . import readings

PLAN = ids.PROJECT / "docs/PHASE_C_HYPOTHESIS_SELECTION_PLAN.md"


def stage(folder: Path, briefs: dict[str, public.Brief]) -> tuple[str, dict, dict]:
    """Leave proposal and numerical ledgers outside the public job."""
    entries = {}
    rows = []
    for code, brief in sorted(briefs.items()):
        for name in readings.KINDS:
            question = readings.packet(brief, name)
            for seed in readings.SEEDS:
                call = delivery.request(question, seed, "direct", name, cap=2048)
                key = worker.digest(call)
                if key in entries:
                    raise ValueError("Duplicate public request")
                entries[key] = [code, name, seed]
                rows.append(call)
    batches = {"public": delivery.plan(rows, PLAN)}
    pin = delivery.manifest(
        folder,
        "public",
        batches,
        {
            "sources": {
                f.name: ids.sha(f)
                for f in (
                    Path(__file__),
                    Path(readings.__file__),
                    Path(public.__file__),
                )
            },
            "requests": entries,
        },
    )
    return pin, entries, batches


def collect(folder: Path, briefs: dict[str, public.Brief], pin: str) -> str:
    """Fail closed on missing receipts or any change to the public experiment."""
    expected, entries, batches = stage(folder, briefs)
    if pin != expected:
        raise ValueError("Changed request plan")
    receipts = delivery.responses(folder, batches)
    replies = {key: [] for key in briefs}
    for key, (code, form, seed) in entries.items():
        rec = receipts[key]
        replies[code].append(
            {
                "request": key,
                "form": form,
                "seed": seed,
                **delivery.cost(rec),
                **readings.decode(rec, briefs[code], form),
            }
        )
    return ids.write(
        folder / "readings.json",
        {
            "plan": pin,
            "replies": replies,
            "consensus": {
                key: readings.agreement(briefs[key], bunch)
                for key, bunch in replies.items()
            },
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--collect")
    a = cli.parse_args()
    texts = public.roster(a.pilot)[1]
    print(
        collect(a.output, texts, a.collect) if a.collect else stage(a.output, texts)[0]
    )
