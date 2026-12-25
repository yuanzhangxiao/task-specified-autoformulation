"""Bind a frozen selection to its public task and original training rows."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from autoformalism.research import formal_task
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import release

from .conditional import Panel


@dataclass(frozen=True)
class PublicCase:
    task: formal_task.Task
    rows: list[dict]
    graph: dict
    names: dict[str, str]

    def series(self, name: str) -> np.ndarray:
        for kind in ("targets", "auxiliaries", "inputs"):
            if name in self.rows[0][kind]:
                return np.asarray([r[kind][name] for r in self.rows], float)
        raise ValueError("Expected an observed time series")

    def panel(self, m: formal_task.Removal) -> Panel:
        """Deduct the indicated additive baseline only under this hypothesis."""
        if m.measured_rate is None:
            raise ValueError("The regulated removal is unobserved")
        times = np.asarray(self.rows[0]["time"], float)
        if any(not np.array_equal(r["time"], times) for r in self.rows):
            raise ValueError("The conditional comparison requires a common clock")
        arguments = {
            c.name: self.series(c.name)
            for c in self.task.channels
            if c.role != "fixed_covariates" and c.name != m.measured_rate
        }
        response = self.series(m.measured_rate) - self.series(m.baseline)
        return Panel(times, arguments, response, m.source)


def read_case(compiled: Path, key: str, item: dict, archive: ZipFile) -> PublicCase:
    """Only access the training packet and the registered selection receipt."""
    if Path(key).name != key or key in {"", ".", ".."}:
        raise ValueError("Invalid task identifier")
    prompt, rows = release.packet(compiled / key)
    task = formal_task.decode(prompt, rows)
    ref = item["binding"]
    if (
        content_hash(rows) != item["training"]
        or task.model_dump(mode="json") != ref["formal"]
        or prompt.splitlines()[1] != item["document"]
    ):
        raise ValueError("Changed training packet or interpretation")
    selection = ids.check(
        json.loads(archive.read(ref["public"] + "/selection.json")), ref["selection"]
    )
    return PublicCase(task, rows, selection["graph"], ref["names"])


def public_code(local: tuple[str, ...]) -> dict:
    base = Path(__file__).resolve().parent
    scripts = base.parent
    shared = (
        "graph_release/locks",
        "graph_release/release",
        "graph_release/panel",
        "formal_evaluation/freeze",
        "formal_evaluation/identity",
        "orion_training",
        "orion_complements",
        "ordered_assessment/storage",
    )
    return {n: ids.sha(scripts / (n + ".py")) for n in (*shared, *local)}
