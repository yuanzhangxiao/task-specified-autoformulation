"""Read-only reconstruction for figures. Displaying a pair never affects the test."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.special import softmax

from scripts.graph_release.basis import Term
from scripts.orion_constructed import mechanism

from . import audit, task


def events(x: np.ndarray, q: int):
    """Sort by design alone. Orient each pair from smaller to larger input norm."""
    groups = defaultdict(list)
    for i, v in enumerate(np.delete(x, q, axis=1)):
        groups[tuple(v.ravel())].append(i)
    pairs = []
    for members in groups.values():
        if len(members) != 2:
            raise ValueError("Expected disjoint pairs for this illustration")
        a, b = sorted(members, key=lambda i: -np.linalg.norm(x[i, q]))
        pairs.append((a, b))
    return pairs


def response(case: task.Task, model: dict) -> np.ndarray:
    """Use the stored physical gains, never fitted values from assessment."""
    fit = model["detail"]
    terms = tuple(Term.parse(t) for t in fit["terms"])
    d = case.d
    values = np.zeros((len(d.b), d.steps + 1))
    if terms:
        x = task.features(case, terms, train=False)
        values[:, 1:] = (x @ np.array(fit["gains"])).reshape(len(d.b), d.steps)
    return values + case.start


def _legend(name, fit, mass):
    display = []
    for item, w in zip(fit, mass, strict=True):
        model = item["detail"]
        display.append(
            {
                "weight": float(w),
                "terms": model["terms"],
                "gains": model["gains"],
                "cost": model["cost"],
                "states": model["modes"],
                "name": item["name"],
                "equations": model["equations"],
            }
        )
    return {name: display}


def _class_laws(case: task.Task, members: list[dict]) -> tuple:
    """Three conditional means and individual graph predictions."""
    choices = {}
    means = {}
    all_mean = np.zeros((len(case.d.b), case.d.steps + 1))
    for name in "NCH":
        selected = [m for m in members if m["label"] == name]
        if not selected:
            raise ValueError("Cannot draw missing classes")
        weights = np.array([m["logweight"] for m in selected])
        forecasts = np.asarray([response(case, m) for m in selected])
        means[name] = np.concatenate(
            [np.einsum("i,ijk->jk", softmax(weights), forecasts)[None], forecasts]
        )
        all_mean += np.einsum("i,ijk->jk", np.exp(weights), forecasts)
        choices.update(_legend(name, selected, softmax(weights)))
    return choices, means, all_mean


def pairs(case: task.Task, forecast: dict, obs, clean):
    """Prefer the largest forecast after return, breaking ties by total separation."""
    d = case.d

    def series(v):
        return np.round(np.asarray(v), 7).tolist()

    plots = []
    for a, b in events(d.b, d.query):
        curves = {h: forecast[h][:, a] - forecast[h][:, b] for h in "NCH"}
        audit.check(
            np.allclose(curves["N"], 0, rtol=0, atol=1e-10), "Effect from an N model"
        )
        delta = d.b[a, d.query] - d.b[b, d.query]
        audit.check(
            np.allclose(curves["C"][:, delta == 0], 0, rtol=0, atol=1e-10),
            "Memory from a C model",
        )
        plots.append(
            {
                "i": a,
                "j": b,
                "input": series(delta),
                "observed": series(obs[a] - obs[b]),
                "truth": series(clean[a] - clean[b]),
                "c": series(curves["C"]),
                "h": series(curves["H"]),
                "gap": float(np.linalg.norm(curves["C"][0] - curves["H"][0])),
                "after": float(np.linalg.norm(curves["H"][0, delta == 0])),
            }
        )
    return sorted(plots, key=lambda r: (-r["after"], -r["gap"]))


def casefile(data: audit.Evidence, r: dict, private: dict, cfg: dict) -> dict:
    """Validate the plotted responses against the MSE recorded before unblinding."""
    key = r["id"]
    record = data.issued[key]
    case = task.prepare(data.packets[key], cfg)
    obs = np.asarray(data.outcomes[key]["y"])
    choices, forecasts, mixture = _class_laws(case, record["menus"]["graph"])
    s = r["probabilities"]["graph"]
    mse = np.mean(((mixture - obs)[:, 1:] / case.d.sd) ** 2)
    audit.check(
        np.isclose(mse, s["mse_sd2"], rtol=1e-9, atol=1e-11),
        "Forecast reconstitution failed",
    )
    # Evaluator-only overlay on the fixed pair display.
    clean = mechanism.clean(private, r["label"], case.d.b)
    plots = pairs(case, forecasts, obs, clean)
    return {
        k: r[k]
        for k in ("id", "label", "source", "stratum", "family", "support", "decisions")
        if k in r
    } | {
        "source": case.source,
        "scale": case.info["scale"],
        "sd": case.d.sd,
        "clock": case.d.time.tolist(),
        "start": case.start,
        "choices": choices,
        "pairs": plots,
        "measured": record["dimensions"],
        "ranks": r["ranks"]["graph"],
        "fit": s["fit"],
        "prob": r["submission"]["graph"]["prob"],
        "warning": s["withhold"],
        "span": s["span"],
        "questions": r["specification"]["questions"],
    }


def all_cases(data: audit.Evidence):
    private = {d["block"]: d for d in data.private["designs"]}
    cfg = task.settings()
    return [casefile(data, r, private[r["block"]], cfg) for r in data.rows]
