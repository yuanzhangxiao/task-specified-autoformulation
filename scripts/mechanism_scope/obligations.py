"""Lock the interpretation of a public panel before model selection."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.feedback_paths import public
from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import training
from scripts.process_evidence import interpret

from . import compiler, reading

METHOD = ids.PROJECT / "docs/PHASE_C_MECHANISM_SCOPE_METHOD.md"


def public_only(base: Path):
    """Read just public roles and cached public language interpretations."""
    src = training.Sources.at(base, base / reading.SOURCES)
    briefs = public.roster(src.original.pilot)[1]
    votes = ids.read(src.selection / "readings.json", training.READING)["consensus"]
    proposals = ids.read(src.root / "processes.json", reading.PUBLIC_NOMINATIONS)[
        "readings"
    ]
    if briefs.keys() != votes.keys() or votes.keys() != proposals.keys():
        raise ValueError("Incomplete public nomination panel")
    return briefs, {
        k: interpret.bind(b, votes[k], proposals[k]) for k, b in briefs.items()
    }


def bind(base: Path, folder: Path, pin: str):
    """Compute all schedules of obligations without training evidence."""
    raw = ids.read(folder / "scope.json", pin)
    briefs, earlier = public_only(base)
    by_task = compiler.compile_all(briefs, earlier, raw)
    return {
        "scope": pin,
        "reader": raw["plan"],
        "plan": ids.sha(reading.PLAN),
        "method": ids.sha(METHOD),
        "compiler": ids.sha(Path(compiler.__file__)),
        "source": ids.sha(Path(__file__)),
        "prior": ids.content_hash(earlier),
        "tasks": by_task,
    }


def lock(base: Path, folder: Path, prompts: Path, blind: str, planned: str):
    roster = reading.roster(base, prompts, blind)
    pin = reading.collect(folder, roster, blind, planned)
    receipt = ids.write(folder / "obligations.json", bind(base, folder, pin))
    return pin, receipt[ids.DIGEST]


def load(base: Path, folder: Path, seal: str):
    data = ids.read(folder / "obligations.json", seal)
    if ids.content_hash(bind(base, folder, data["scope"])) != seal:
        raise ValueError("Different scientific checklist")
    return data["tasks"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("prompts", type=Path)
    cli.add_argument("blind")
    cli.add_argument("plan")
    a = cli.parse_args()
    print(*lock(a.base, a.folder, a.prompts, a.blind, a.plan))
