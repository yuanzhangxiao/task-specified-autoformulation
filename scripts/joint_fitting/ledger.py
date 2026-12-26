"""Bind both slot rosters to exactly the same complete public training packets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from scripts.feedback_paths import graph, integrate, issue, trials
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids

HISTORY = "f0ab5f7c147ae72fae45b82be28bf8c22bdf64b31515ec4dcf07278609f7a9fd"
SLOTS = 20
EVENTS = 16


@dataclass(frozen=True)
class Assignment:
    """Only training data and fixed invitations are handed to the numerical run."""

    key: str
    brief: Brief
    data: integrate.Data
    binding: str
    rosters: dict[str, list[str]]
    records: dict[str, dict]

    def physical(self, name: str) -> str:
        """Do not permute effects, flows, states or parameter coordinates."""
        receipt = self.records[name]
        option = receipt["option"]
        return ids.content_hash(
            [self.binding, option["model"], option["start"], receipt["result"]]
        )


def _names(keys: list[str]) -> None:
    if (
        len(keys) != SLOTS
        or len(set(keys)) != SLOTS
        or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", k) for k in keys)
    ):
        raise ValueError("Need distinct safe slot names for the entire arm")


def _joint(directory: Path, pin: str) -> dict:
    roster = ids.read(directory / "roster.json", pin)
    _names(list(roster["trials"]))
    return {
        name: ids.read(directory / f"{name}.json", digest)
        for name, digest in roster["trials"].items()
    }


def _check_receipts(brief: Brief, records: dict[str, dict]) -> None:
    for receipt in records.values():
        ids.exact(receipt, {ids.DIGEST, "plan", "result", "option"})
        trials.charge(receipt["result"])
        option = receipt["option"]
        if type(option["start"]) is not int or option["start"] not in (0, 1):
            raise ValueError("Unexpected initialization")
        graph.restore(brief, option["model"])


def load(study: trials.Study, joint: Path | None, pin: str | None) -> list[Assignment]:
    """Read full tasks from sealed manifests. No request book or half-task access."""
    if (joint is None) != (pin is None):
        raise ValueError("Supply both the joint fitting directory and its pin")
    _, briefs, parents = study.load()
    old = ids.read(study.folder / "all.json", HISTORY)
    if old["plan"] != ids.content_hash(trials.protocol()):
        raise ValueError("Primary implementation changed")
    keys = sorted(f"{code}/full" for code in briefs)
    if set(keys) != {k for k in old["tasks"] if k.endswith("/full")}:
        raise ValueError("Incomplete original full-training roster")
    if joint is not None:
        new = ids.read(joint / "manifest.json", pin)["tasks"]
        if set(keys) != set(new):
            raise ValueError("Joint roster mismatch")
    assignments = []
    for key in keys:
        brief = briefs[key.split("/")[0]]
        info, receipts = issue.read_trials(
            study.folder / "fits" / key, old["tasks"][key]
        )
        if (
            info["key"] != key
            or info["plan"] != old["plan"]
            or info["parent"] != parents[key]["parent"]
        ):
            raise ValueError("Different original parent or trial plan")
        data, _, raw = study.training(key, brief, info["parent"])
        if data.info != info["settings"] or len(raw["rows"]) != EVENTS:
            raise ValueError("Mismatched scales or event coverage")
        roster = {"H": info["rosters"]["H"]}
        _names(roster["H"])
        records = {name: receipts[name] for name in roster["H"]}
        if joint is not None:
            more = _joint(joint / key, new[key])
            if more.keys() & records.keys():
                raise ValueError("Overlapping slot labels")
            records.update(more)
            roster["J"] = sorted(more)
        _check_receipts(brief, records)
        binding = ids.content_hash(
            [brief.task.model_dump(mode="json"), data.info, raw["rows"]]
        )
        assignments.append(Assignment(key, brief, data, binding, roster, records))
    return assignments
