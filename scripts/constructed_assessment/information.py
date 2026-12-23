"""Evaluator-only design diagnostics. Do not pass truth to graph search."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

from scripts.ordered_assessment import geometry
from scripts.orion_constructed import generate, mechanism

from . import audit


def ceilings(mu: np.ndarray, g: geometry.Geometry, alpha: float) -> dict:
    """Power against a *known* mean direction, without any graph estimation."""
    if (
        not 0 < alpha < 1
        or mu.shape != (g.events * g.steps,)
        or not np.isfinite(mu).all()
    ):
        raise ValueError("Invalid standardised mean or decision level")
    x, z = (m @ mu for m in g.basis())
    total = float(np.hypot(np.linalg.norm(x), np.linalg.norm(z)))
    lag = float(np.linalg.norm(z))

    def power(norm, dims):
        # The registered rule cannot make a call without the relevant coordinates.
        return float(ndtr(ndtri(alpha) + norm)) if dims else 0.0

    return {
        "x": float(np.linalg.norm(x)),
        "z": lag,
        "all": total,
        "power": power(total, len(x) + len(z)),
        "history_power": min(power(total, len(x) + len(z)), power(lag, len(z))),
        "current_coordinates": len(x),
        "memory_coordinates": len(z),
    }


def oracle(data: audit.Evidence, alpha: float) -> dict:
    """Verify all hidden draws, then compute an upper limit for the observed design."""
    rows = {r["id"]: r for r in data.rows}
    out = {}
    for d in data.private["designs"]:
        # The custodian regenerates from independently committed parameters and
        # checks exact equality of every indistinguishable pair before measurement.
        regenerated = generate.simulate(d)
        for member in d["members"]:
            key = member["name"]
            row = rows[key]
            audit.check(
                member["label"] == row["label"]
                and d["block"] == row["block"]
                and d["family"] == row["family"]
                and d["stratum"] == row["stratum"],
                "Incorrect evaluator label",
            )
            x = np.asarray(data.packets[key]["b"]["x"])
            audit.check(
                regenerated[key]
                == {"public": data.packets[key], "held": data.outcomes[key]},
                "Generator fails to reproduce observed panels",
            )
            signal = mechanism.clean(d, row["label"], x)
            law = geometry.build(x, d["query"])
            audit.check(
                list(law.dimensions) == data.issued[key]["dimensions"],
                "Different interventions",
            )
            r = ceilings(((signal[:, 1:] - d["start"]) / d["sd"]).ravel(), law, alpha)
            if row["label"] == "N":
                audit.check(r["all"] < 1e-10, "Spurious noiseless effect")
            if row["label"] != "H":
                audit.check(r["z"] < 1e-10, "Spurious noiseless memory")
            out[key] = r
    audit.check(out.keys() == rows.keys(), "Missing counterfactual")
    return out


def limits(rows: list[dict], info: dict, primary: str) -> dict:
    """Distinguish design gaps, exact silence and weak effects without tuning a cut."""
    out = {}
    for depth, eligible, norm, power in (
        (1, "CH", "all", "power"),
        (2, "H", "z", "history_power"),
    ):
        items = [
            (info[r["id"]], r["decisions"][primary] >= depth)
            for r in rows
            if r["label"] in eligible
        ]
        groups = {
            "all": items,
            "no_comparison": [],
            "silent_on_design": [],
            "observable": [],
        }
        for record, hit in items:
            dims = (
                record["memory_coordinates"]
                + (depth == 1) * record["current_coordinates"]
            )
            kind = (
                "no_comparison"
                if not dims
                else "silent_on_design"
                if record[norm] < 1e-10
                else "observable"
            )
            groups[kind].append((record, hit))
        out[power] = {
            k: {
                "n": len(v),
                "hits": sum(int(h) for r, h in v),
                "known_direction_total": float(sum(r[power] for r, h in v)),
            }
            for k, v in groups.items()
        }
    return out
