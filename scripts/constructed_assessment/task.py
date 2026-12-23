"""A signed response, declared input schedules and a query held out of search."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import basis, construct, language
from scripts.ordered_assessment import bank, storage, transfer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/phase_c_constructed_assessment_v1.json"
DIGEST = "4cb096487e810328277f35b547d883e0f3d60e50d9f00139b1ef550649945cbe"
PLAN = ROOT / "docs/PHASE_C_CONSTRUCTED_PLAN.md"
PLAN_DIGEST = "dea4f67a598c53b61ccf001241e180b154217c92131d4fd5cbba50f4a1726619"


def settings():
    if ids.sha(PLAN) != PLAN_DIGEST:
        raise ValueError("Changed study plan")
    return storage.read(CONFIG, DIGEST)


@dataclass(frozen=True)
class Task:
    """The assessment input type has no place for a response from panel B."""

    d: bank.Design
    y: np.ndarray
    source: str
    target: str
    rows: list[dict]
    rule: dict
    info: dict
    design_id: str

    @property
    def a(self):
        return self.d.response(self.y, fitting=True)

    @property
    def start(self):
        return float(self.y[0, 0])

    def outcome(self, record: dict):
        """Validate all events and exact starts before looking at residuals."""
        ids.exact(record, {"y"})
        v = transfer.numeric(record["y"])
        response = self.d.response(v, fitting=False)
        if v[0, 0] != self.start:
            raise ValueError("Different B start")
        return response


def prepare(packet: dict, cfg: dict, *, background: str = "") -> Task:
    """Only independent background clauses may restrict the search.

    Channel i has the portable name x{i}. Treat the queried clause separately.
    Numerical order and operations never depend on case names or task prose.
    """
    ids.exact(packet, {"time", "query", "sd", "a", "b"})
    ids.exact(packet["a"], {"x", "y"})
    ids.exact(packet["b"], {"x"})
    t, noise = transfer.numeric(packet["time"]), transfer.numeric(packet["sd"])
    if noise.ndim != 0:
        raise ValueError("Specify one measurement SD")
    d = bank.Design(
        t,
        packet["query"],
        transfer.numeric(packet["a"]["x"]),
        transfer.numeric(packet["b"]["x"]),
        float(noise),
        cfg["prior_sd_units"] * float(noise),
    )
    if d.a.shape[1] * 2 > cfg["width"]:
        raise ValueError(
            "Insufficient width for one direct and one filtered slot per input"
        )
    y = transfer.numeric(packet["a"]["y"])
    d.response(y, fitting=True)
    channels = [f"x{i}" for i in range(d.a.shape[1])]
    rows = [
        {
            "trajectory_id": f"train_{i:04d}",
            "time": t.tolist(),
            "targets": {"y": obs.tolist()},
            "inputs": dict(zip(channels, x.tolist(), strict=True)),
            "auxiliaries": {},
            "covariates": {},
        }
        for i, (x, obs) in enumerate(zip(d.a, y, strict=True))
    ]
    text = f"Predict y. Use observed initial values. Gaussian SD for y = {d.sd}."
    c = language.interpret(text + " " + background, rows)
    u = channels[d.query]
    if any(f.source == u for clause in [*c["required"], c["excluded"]] for f in clause):
        raise ValueError("The queried restriction cannot enter the background")
    if c["domains"]:
        raise ValueError("Coefficient integration here requires an unrestricted output")
    design_id = content_hash(
        [storage.array_digest(x) for x in (t, d.a, d.b)] + [d.query, d.sd]
    )
    return Task(d, y, u, "y", rows, c, basis.settings(rows, c), design_id)


def features(task: Task, terms: tuple[basis.Term, ...], *, train: bool) -> np.ndarray:
    """Realize the portable grammar with exact right-continuous held inputs.

    A mode receives the preceding level. A zero rate denotes integration.
    A negative rate denotes an algebraic term with its initial value removed.
    Every returned matrix has one row per post-start event sample.
    """
    d = task.d
    x = d.a if train else d.b
    values = []
    rates = np.array([term.rate for term in terms])
    t = d.time_unit()
    for one in x:
        signals = {f"x{i}": v for i, v in enumerate(one)}
        mesh = basis.Grid(t, signals, {k: v[0] for k, v in signals.items()}, 1)
        drive = np.column_stack(
            [basis._drive(mesh, term, task.info["scale"]) for term in terms]
        )
        z = np.zeros_like(drive)
        for r in set(rates):
            cols = rates == r
            f = drive[:, cols]
            if r < 0:
                z[:, cols] = f - f[0]
            elif r == 0:
                z[1:, cols] = np.cumsum(np.diff(t)[:, None] * f[:-1], axis=0)
            else:
                z[:, cols] = bank.filtered(t, f.T, float(r)).T
        values.append(z[1:])
    result = np.vstack(values)
    if not np.isfinite(result).all():
        raise ArithmeticError("Non-finite features")
    return result


def library(task: Task, expanded: bool) -> tuple[basis.Term, ...]:
    """Keep distinct drivers even if this panel cannot distinguish them."""
    proposed = basis.vocabulary(task.rule, task.info, task.target, expanded=expanded)
    return tuple(
        t
        for t in proposed
        if t.shape != "difference" or task.rows[0]["inputs"][t.sources[0]][0] != 0
    )


def nominate(task: Task, terms: tuple[basis.Term, ...], x: np.ndarray, width: int):
    """All input roles receive equal access to direct and dynamic terms."""
    reserve = [
        i for i, t in enumerate(terms) if t.shape == "linear" and t.rate in (-1, 4)
    ]
    chosen, log = construct._nominate(x, task.a * task.d.sd, terms, width)
    pick = tuple(dict.fromkeys([*reserve, *chosen]))[:width]
    return pick, log
