"""Restore one protected graph and simulate the same response on all feedback paths."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from scripts.coupled_revision import numeric, review
from scripts.formal_ablations import design
from scripts.latent_hybrid import chain
from scripts.protected_rehearsal import predict
from scripts.shape_screen import flow

from . import dynamics as dyn


@dataclass
class System:
    record: dict
    team: object
    model: dict
    parts: int
    scales: dict
    events: list[dict]
    item: dict
    law: flow.Law

    def hypothesis(self, cal: dyn.Scale, kind: str) -> flow.Law:
        return dyn.compile_law(self.law, self.item, self.events, cal, kind)


def bind(parent: Path, route: dict, task: dict, events: list[dict]) -> System:
    """Rebuild a validated equation graph without access to post-start targets."""
    binding = task["binding"]
    public = binding["public"]
    if route["document"] != task["document"] or any("targets" in r for r in events):
        raise ValueError("Changed public request")
    item = route["item"]
    if (
        binding["names"][item["driver"]] != route["role"]["driver"]
        or binding["names"][item["target"]] != route["role"]["recipient"]
        or route["role"]["quantity"] != item["receiver"]
        or route["role"]["sign"] != np.sign(item["direct_slope"])
    ):
        raise ValueError("Different route")
    extra = route["extra"]
    if extra:
        archived = chain.check(
            parent / "chain" / route["case"], extra["checkpoint"], extra["receipt"]
        )
        record, rule, proof = (archived[k] for k in ("record", "rule", "proof"))
        if record["origin"]["public"] != public or not extra["active"]:
            raise ValueError("Changed starting model")
    else:
        archived, ordering, models, proof = predict.load(
            design.ROOT / "run/connected" / public, binding["selection"]
        )
        if ordering["public"] != public:
            raise ValueError("Different frozen selection")
        record, rule = models[ordering["order"][0]], archived["primary"]
    team, graph = predict.bind(record, rule, proof, events)
    if (
        graph != archived["graph"]
        or {binding["names"][k]: v for k, v in archived["scales"].items()}
        != task["scales"]
    ):
        raise ValueError("Different graph or scales")
    law = numeric.bundle(team, rule["model"])
    dyn.verify(law, item, events)
    return System(
        record,
        team,
        rule["model"],
        rule["parts"],
        archived["scales"],
        events,
        item,
        law,
    )


def matched(y, other, scales: list) -> float:
    """Largest target disagreement in training standard deviations."""
    if np.shape(y) != np.shape(other) or np.shape(y)[-1] != len(scales):
        raise ValueError("Misaligned verification")
    value = float(np.max(np.abs((np.asarray(y) - np.asarray(other)) / scales)))
    if not math.isfinite(value):
        raise ArithmeticError("Nonfinite comparison")
    return value


def _domains(sys: System, forecast: numeric.Forecast, serial: bool) -> list:
    if serial:
        # A new dynamical coordinate precedes the old algebraic coordinates.
        n = sys.law.core.size1_in(0)
        forecast = replace(
            forecast, low=np.delete(forecast.low, n), high=np.delete(forecast.high, n)
        )
    return review.domains(sys.record, sys.team, sys.model, forecast)


def simulate(sys: System, law: flow.Law, kind: str, params: list) -> dict:
    """Record failures and domain warnings without treating them as evidence."""
    at = dyn.point(law, params)
    scales = [sys.scales[k] for k in law.targets]
    try:
        n = sys.parts
        coarse = numeric.Engine(at, n // 2)()
        while True:
            fine = numeric.Engine(at, n)()
            gap = matched(fine.y, coarse.y, scales)
            if gap <= 1e-5:
                break
            if n >= max(64, sys.parts * 2):
                raise ArithmeticError("Grid disagreement")
            n, coarse = 2 * n, fine
        warnings = sorted(
            {v for o in (coarse, fine) for v in _domains(sys, o, kind == "serial")}
        )
        curves = review.split(sys.events, law.targets, fine.y)
        for ev, row in zip(sys.events, curves, strict=True):
            for target in sys.record["measured_starts"]:
                if not np.isclose(
                    row[target][0], ev["initial"][target], rtol=1e-10, atol=1e-9
                ):
                    raise ArithmeticError("Changed observed start")
        return {
            "params": params,
            "parts": n,
            "gap": gap,
            "warnings": warnings,
            "curves": curves,
        }
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {
            "params": params,
            "warnings": [str(exc) or "integration"],
            "curves": None,
        }


def equality(sys: System, first: dict, alias: dict) -> float:
    if not first["curves"] or first["params"] != alias["params"] or not alias["curves"]:
        raise ValueError("Cannot verify coordinate control")

    def matrix(test):
        return np.vstack(
            [
                np.column_stack([row[k] for k in sys.law.targets])
                for row in test["curves"]
            ]
        )

    gap = matched(
        matrix(first), matrix(alias), [sys.scales[k] for k in sys.law.targets]
    )
    if gap > 1e-7 or alias["warnings"] != first["warnings"]:
        raise ArithmeticError("Equivalent representations diverged")
    return gap
