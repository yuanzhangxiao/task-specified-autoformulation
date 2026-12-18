"""Typed Autoformalism graph family coupling cellular dynamics to Auke's lesions."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.integrate import cumulative_simpson

from autoformalism.schemas.base import StrictSchema
from scripts import deg_ode_bridges as previous
from scripts import deg_ode_family as cell
from scripts import deg_ode_search as search
from scripts import deg_shapes as ages

ROOT = Path("output/deg-study/hybrid")
PROMPT = Path("docs/DEGREGORI_HYBRID_PROMPT.md")
EQUATIONS = {
    "linear": "clock",
    "mutant": "q1",
    "advanced": "q2",
    "firsthit": "u*p0",
    "secondhit": "u*p1",
    "single": "p1",
    "sweep": "gain*p0*(p1+2*range2*p2+3*range3*p3+4*range4*p4)",
    "share": "q2/max(q1,1e-15)",
}
CONVERSION = {
    "mutant": "mutant",
    "advanced": "advanced",
    "baseM": "mutant",
    "baseQ": "advanced",
    "baseShare": "share",
    "baseSweep": "sweep",
}
BASE = {"power", "flat", "baseM", "baseQ", "baseShare", "baseSweep"}
LIMITS = {
    "logbase": (-10.0, -1.0),
    "loggain": (-8.0, 1.6),
    "power": (1.0, 12.0),
    "center": (0.0, 90.0),
    "width": (2.0, 45.0),
}


class Proposal(StrictSchema):
    """Constrain every proposed dependency before instantiating the equations."""

    emergence: Literal[
        "linear", "mutant", "advanced", "firsthit", "secondhit", "single", "sweep"
    ]
    conversion: Literal[
        "power",
        "flat",
        "mutant",
        "advanced",
        "baseM",
        "baseQ",
        "baseShare",
        "baseSweep",
    ]
    timing: Literal["fixed", "spread", "mixture"]

    @property
    def tag(self) -> str:
        return f"{self.emergence}-{self.conversion}-{self.timing}"

    @property
    def arm(self) -> str:
        e = self.emergence != "linear"
        h = self.conversion in CONVERSION
        return (
            ("both" if h else "emergence") if e else ("conversion" if h else "control")
        )

    @property
    def free(self) -> list[str]:
        names = []
        if self.conversion in BASE:
            names.append("logbase")
        if self.conversion != "flat":
            names.append("loggain")
        if self.conversion == "power":
            names.append("power")
        if self.timing == "mixture":
            names.append("center")
        if self.timing != "fixed":
            names.append("width")
        return names

    def expand(self, x: np.ndarray) -> dict[str, float]:
        """Translate bounded coordinates into shared nonnegative coefficients."""
        vals = dict(zip(self.free, x, strict=True))
        if any(not LIMITS[k][0] <= v <= LIMITS[k][1] for k, v in vals.items()):
            raise ValueError("Out-of-domain coefficients")
        gain = np.exp(vals.get("loggain", -np.inf))
        # The positive expansion flux has units per year, the fractions do not.
        return {
            "base": float(np.exp(vals.get("logbase", -np.inf))),
            "increment": float(gain),
            "power": float(vals.get("power", 1.0)),
            "center": float(vals.get("center", 50.0)),
            "width": float(vals.get("width", 0.0)),
        }


def proposals() -> list[Proposal]:
    """Enumerate the cellular, emergence, conversion and timing choices."""
    prop = Proposal.model_json_schema()["properties"]
    return [
        Proposal(emergence=e, conversion=h, timing=t)
        for e in prop["emergence"]["enum"]
        for h in prop["conversion"]["enum"]
        for t in prop["timing"]["enum"]
        if t == "fixed" or e != "linear" or h in CONVERSION
    ]


@lru_cache
def frozen() -> dict:
    """Load the original cellular fit without any registry adjustment."""
    result = search.locked()
    if result["spec"] != {"cap": 4, "closure": "range"}:
        raise ValueError("Cellular formula changed")
    return result


def build(spec: Proposal, params: dict, beta: float) -> tuple[dict, dict]:
    """Create the full joint ODE for an individual selection schedule."""
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("Positive entry scale required")
    model = frozen()
    _, f = cell.construct(cell.Proposal(**model["spec"]))
    eq = f["equations"] | {
        "clock": "1",
        "entry": "beta*(" + EQUATIONS[spec.emergence] + ")",
    }
    initial = f["initializers"] | {"clock": "0", "lesions": "0", "diagnoses": "0"}
    param = model["params"] | {"beta": beta}
    terms = []
    if spec.conversion in BASE:
        terms.append("base")
        param["base"] = params["base"]
    if spec.conversion != "flat":
        param["increment"] = params["increment"]
        if spec.conversion == "power":
            param["power"] = params["power"]
            terms.append("increment*exp(power*log(max(clock/100,1e-15)))")
        else:
            terms.append("increment*(" + EQUATIONS[CONVERSION[spec.conversion]] + ")")
    eq.update(
        hazard="+".join(terms),
        lesions="entry-hazard*lesions",
        diagnoses="hazard*lesions",
    )
    return cell.bind(eq, initial, param)


def simulate(graph: dict, formula: dict, names: list, resolution: int) -> np.ndarray:
    """Roll out every reference schedule using the existing Autoformalism engine."""
    model = cell.af._Rollout(graph, formula, names, 1)
    records = [model.record(cell.row(s, resolution)) for s in previous.CASES]
    trajectory = model.run(
        records, [formula["parameters"][k] for k in model.parameters]
    )
    return np.stack([y for y, _ in trajectory], axis=1)


@lru_cache
def library(resolution: int = 8) -> tuple[dict, dict]:
    """Calculate the common forcings and their integrals once, with no outcomes."""
    if resolution < 2 or resolution % 2:
        raise ValueError("Need even steps per year")
    model = frozen()
    _, f = cell.construct(cell.Proposal(**model["spec"]))
    g, f = cell.bind(
        f["equations"] | EQUATIONS | {"clock": "1"},
        f["initializers"] | {"clock": "0"},
        model["params"],
    )
    names = list(EQUATIONS)
    value = simulate(g, f, names, resolution)
    if value.min() < -1e-10:
        raise ArithmeticError("Negative cellular rate input")
    raw = dict(zip(names, value, strict=True))
    cumul = {
        k: cumulative_simpson(a, dx=1 / resolution, axis=-1, initial=0)
        for k, a in raw.items()
    }
    return raw, cumul


def integrate(
    source: np.ndarray, hazard_integral: np.ndarray, resolution: int
) -> np.ndarray:
    """Solve L'=source-hL by integrating factor, returning annual stocks."""
    if resolution < 2 or resolution % 2 or source.shape != hazard_integral.shape:
        raise ValueError("Mismatched or odd calculation grid")
    exponential = np.exp(hazard_integral)
    v = source * exponential
    pairs = v[:, 0:-2:2] + 4 * v[:, 1::2] + v[:, 2::2]
    annual = pairs.reshape(len(v), 100, resolution // 2).sum(2) / (3 * resolution)
    stocks = np.cumsum(annual, axis=1) / exponential[:, resolution::resolution]
    return np.pad(stocks, ((0, 0), (1, 0)))


def conditional(
    spec: Proposal, params: dict, resolution: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Unscaled annual conversions and age-specific stocks for all schedules."""
    raw, cumul = library(resolution)
    time = raw["linear"]
    h = params["base"] * time
    if spec.conversion == "power":
        p = params["power"]
        h += params["increment"] * time * (time / 100) ** p / (p + 1)
    elif spec.conversion != "flat":
        h += params["increment"] * cumul[CONVERSION[spec.conversion]]
    lesions = integrate(raw[spec.emergence], h, resolution)
    entered = cumul[spec.emergence][:, ::resolution]
    return np.diff(entered - lesions, axis=-1), lesions


def mix(params: dict) -> np.ndarray:
    """Use the previous discrete normal timing family, not its fitted values."""
    return ages.mix(params["center"], params["width"])
