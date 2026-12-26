"""Read only the approved public descriptions for hypothesis generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.research.formal_task import Path as Mechanism
from autoformalism.research.formal_task import Task
from scripts.formal_evaluation import identity as ids

PLAN = ids.PROJECT / "docs/PHASE_C_FEEDBACK_PATHS_PLAN.md"
PILOT = "812b736c039ee211ef76ea52a85af956b975dabb3ccb6bd0bffc9658af6cb6f1"


@dataclass(frozen=True)
class Brief:
    """Map positions to names once. Numerical roles do not carry names."""

    text: str
    task: Task

    @property
    def keys(self) -> dict[str, str]:
        targets = self.task.names("targets")
        signals = [
            c.name
            for c in self.task.channels
            if c.role != "targets" and c.use != "excluded"
        ]
        return {f"y{i + 1}": v for i, v in enumerate(targets)} | {
            f"u{i + 1}": v for i, v in enumerate(signals)
        }

    @property
    def y(self) -> tuple[str, ...]:
        return tuple(k for k in self.keys if k.startswith("y"))

    @property
    def u(self) -> tuple[str, ...]:
        return tuple(k for k in self.keys if k.startswith("u"))

    def clauses(self) -> list[tuple[str, str, str]]:
        reverse = {v: k for k, v in self.keys.items()}
        out = []
        for m in self.task.mechanisms:
            if not isinstance(m, Mechanism):
                raise ValueError("Unsupported formal mechanism")
            out.append((reverse[m.source], reverse[m.target], m.kind))
        return out

    @property
    def required(self) -> tuple[str, ...]:
        return tuple(
            k for k, v in self.keys.items() if v in self.task.inputs("required")
        )


def roster(pilot: Path, pin: str = PILOT) -> tuple[dict, dict[str, Brief]]:
    """Bind by public text, never by the system or presentation label."""
    index = ids.read(pilot / "staging.json", pin)
    if ids.sha(pilot / "intake.json") != index["intake"]:
        raise ValueError("Unrecognized intake")
    records = json.loads((pilot / "intake.json").read_bytes())["packets"]
    briefs = {}
    for token, record in records.items():
        if Path(token).name != token or token in ("", ".", ".."):
            raise ValueError("Invalid intake key")
        folder = pilot / "intake" / token
        for name in ("task.json", "proposer_prompt.txt"):
            if folder.is_symlink() or ids.sha(folder / name) != record["files"][name]:
                raise ValueError("Changed public text or formal role")
        brief = Brief(
            (folder / "proposer_prompt.txt").read_text(),
            Task.model_validate(read_seal(folder / "task.json")),
        )
        brief.clauses()
        code = record["files"]["proposer_prompt.txt"][:16]
        if code in briefs or not brief.u:
            raise ValueError("Duplicate or undriven public task")
        briefs[code] = brief
        for tag in ("A", "B", "full"):
            if index["tasks"][f"{code}/{tag}"]["intake"] != token:
                raise ValueError("Wrong enrollment")
    if len(index["tasks"]) != 3 * len(briefs):
        raise ValueError("Incomplete design")
    return index, briefs
