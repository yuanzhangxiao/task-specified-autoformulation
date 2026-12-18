"""Autoformalism observation operators for frozen deterministic cell dynamics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from scripts import deg_downturn as incidence
from scripts import deg_ode_family as family
from scripts import deg_ode_search as search
from scripts import deg_shapes as ages
from scripts import deg_simulation as sim
from scripts.deg_blood import save, sha

ROOT = search.data.ROOT / "diagnosis"
# Every hypothesis is a cumulative observation, evaluated at both band edges.
RULES = {
    "all": "a1",
    "window": "a1-a4",
    "contact": "cross",
    "fourth": "hits",
    "pending": "delay",
    "residual": "a1-(1-r)*a4",
    "graded": "(a1-a2)+r*(a2-a3)+r**2*(a3-a4)+r**3*a4",
    "competition": "cross+r*(a1-cross)",
    "first": "1-exp(-r*a1)",
    "second": "1-exp(-r*a2)",
}
TIMINGS = ("single", "width", "mixture")
FREE = tuple(
    k for k in RULES if k in ("first", "second", "residual", "graded", "competition")
)
RATES = ("first", "second")
PRIMARY = "first-mixture"
CASES = tuple(sim.Scenario(f"age{int(t)}", center=float(t)) for t in ages.T)
AUX = {
    "a1": "q1",
    "a2": "q2",
    "a3": "q3",
    "a4": "q4",
    "cross": "p0*q1",
    "hits": "u*p3",
    "waiting": "u*p3-waiting/5",
    "delay": "waiting/5",
}


def build(chosen: dict, rule: str, r: float = 0.1) -> tuple[dict, dict]:
    """Write the cumulative diagnosis equation into the same AF graph."""
    if rule not in RULES or not np.isfinite(r) or not 0 <= r <= 1:
        raise ValueError("Unknown observation")
    _, f = family.construct(family.Proposal(**chosen["spec"]))
    needed = {
        k: v
        for k, v in AUX.items()
        if k in RULES[rule] or (k == "waiting" and rule == "pending")
    }
    equations = f["equations"] | needed | {"diagnoses": RULES[rule]}
    init = f["initializers"] | dict.fromkeys(needed, "0")
    params = chosen["params"] | ({"r": r} if rule in FREE else {})
    return family.bind(equations, init, params)


def run(chosen: dict, rule: str, r: float, resolution: int = 4) -> np.ndarray:
    """Compile a full joint candidate. Annual values are rate integrals."""
    graph, f = build(chosen, rule, r)
    engine = family.af._Rollout(graph, f, ["diagnoses"], 1)
    results = engine.run(
        [engine.record(family.row(c, resolution)) for c in CASES],
        [f["parameters"][k] for k in engine.parameters],
    )
    return np.stack([np.diff(y[0, ::resolution]) for y, _ in results])


def library(chosen: dict, resolution: int = 4) -> dict:
    """Share integrals across observation proposals without recalculating cells."""
    _, f = family.construct(family.Proposal(**chosen["spec"]))
    g, f = family.bind(
        f["equations"] | AUX,
        f["initializers"] | dict.fromkeys(AUX, "0"),
        chosen["params"],
    )
    engine = family.af._Rollout(g, f, list(AUX), 1)
    result = engine.run(
        [engine.record(family.row(c, resolution)) for c in CASES],
        [f["parameters"][k] for k in engine.parameters],
    )
    return {
        name: np.stack([y[i, ::resolution] for y, _ in result])
        for i, name in enumerate(AUX)
    }


def signal(lib: dict, rule: str, r: float) -> np.ndarray:
    """Factored equivalents of RULES for rapid profiling, checked against AF."""
    a, b, c, d = (lib[f"a{i}"] for i in range(1, 5))
    if rule in RATES:
        h = a if rule == "first" else b
        return -np.expm1(-r * h)
    if rule == "residual":
        return a - (1 - r) * d
    if rule == "graded":
        return a - b + r * (b - c) + r * r * (c - d) + r**3 * d
    if rule == "competition":
        return lib["cross"] + r * (a - lib["cross"])
    if rule == "window":
        return a - d
    return lib[RULES[rule]]


def parameters(rule: str, timing: str) -> tuple[list, list]:
    """Fixed finite grids of starts. All observation parameters are bounded."""
    if timing not in TIMINGS or rule not in RULES:
        raise ValueError("Unknown family")
    bounds = [(0, 90), (2, 45)]
    starts = [[50, 14], [35, 9], [65, 22], [75, 12]]
    index = TIMINGS.index(timing)
    bounds = bounds[2 - index :]
    starts = [p[2 - index :] for p in starts]
    if rule in FREE:
        bounds.append((0.0001, 0.5) if rule in RATES else (0, 1))
        seeds = [0.055, 0.015, 0.16, 0.3] if rule in RATES else [0.3, 0.05, 0.8, 0.55]
        starts = [[*x, v] for x, v in zip(starts, seeds, strict=True)]
    return bounds, starts


def unpack(rule: str, timing: str, x: np.ndarray) -> tuple[float, float, float]:
    """Timing center and width, and any link-specific parameter."""
    return (
        float(x[0]) if timing == "mixture" else 50.0,
        float(x[int(timing == "mixture")]) if timing != "single" else 0.0,
        float(x[-1]) if rule in FREE else 0.0,
    )


def fit(lib: dict, rule: str, timing: str, cases: np.ndarray, py: np.ndarray) -> dict:
    """Fit exposures and count deviances on a closed prefix only."""
    if (
        len(cases) not in (8, 12)
        or py.shape != cases.shape
        or not np.all(np.isfinite(cases + py))
        or min(py.min(), cases.min()) <= 0
    ):
        raise ValueError("Require 25-64 or 25-84 counts")
    bounds, starts = parameters(rule, timing)
    n = len(cases)

    def profile(x):
        m, s, r = unpack(rule, timing, x)
        w = ages.mix(m, s)
        # Integrating the conditional rate first preserves within-tissue products.
        annual = w @ np.diff(signal(lib, rule, r), axis=1)
        grouped = ages.group(annual)
        scale = 1e5 * cases.sum() / (py @ grouped[:n])
        return scale, grouped * scale, annual * scale

    def residual(x):
        _, pred, _ = profile(x)
        return incidence.residual(cases, np.maximum(1e-10, pred[:n] * py / 1e5))

    if bounds:
        fits = [
            least_squares(
                residual, x, bounds=np.array(bounds).T, x_scale="jac", max_nfev=240
            )
            for x in starts
        ]
        best = min((z for z in fits if z.success), key=lambda z: z.cost)
        x = best.x
    else:
        x = np.array([])
    scale, pred, annual = profile(x)
    m, s, r = unpack(rule, timing, x)
    burden = ages.group(ages.mix(m, s) @ np.diff(lib["a1"], axis=1))
    if np.min(pred) < -1e-6 or not np.isfinite(pred).all():
        raise ArithmeticError("Invalid registration rate")
    return {
        "rule": rule,
        "timing": timing,
        "center": m,
        "width": s,
        "r": r,
        "scale": scale,
        "parameters": 1 + len(bounds),
        "deviance": float(np.sum(residual(x) ** 2)),
        "predicted": pred.tolist(),
        "mutant": burden.tolist(),
        "oldest": [float(ages.group(annual, end)[-1]) for end in (90, 95, 100)],
    }


def plan() -> dict:
    """Persist all preconditions and the mechanism nominated before transfer."""
    return {
        "primary": PRIMARY,
        "timing": TIMINGS,
        "links": RULES,
        "age_input": [25, 84],
        "endpoint": "85+, main uniform 85 to just below 95",
        "inputs": {
            p.name: sha(p)
            for p in (
                Path(__file__),
                Path(ages.__file__),
                Path(incidence.__file__),
                incidence.COUNTS,
                search.ROOT / "locked.json",
            )
        },
    }


def europe() -> dict:
    """Freeze retrospective Europe diagnostics and independently replay joint ODEs."""
    chosen = search.locked()
    save(ROOT / "plan.json", plan())
    cases, py = incidence.read_counts(incidence.COUNTS)
    observed = cases / py * 1e5
    lib = library(chosen)
    results = {}
    for key in RULES:
        for timing in TIMINGS:
            name = f"{key}-{timing}"
            path = ROOT / "fits" / f"{name}.json"
            if not path.exists():
                early = fit(lib, key, timing, cases[:8], py[:8])
                main = fit(lib, key, timing, cases[:12], py[:12])
                save(path, {"early": early, "closed": main})
            row = json.loads(path.read_text())
            main = row["closed"]
            error = np.abs(np.array(main["predicted"]) / observed - 1) * 100
            validation = (
                np.abs(np.array(row["early"]["predicted"]) / observed - 1) * 100
            )
            w = ages.mix(main["center"], main["width"])
            r = main["r"]
            g, f = build(chosen, key, r)
            save(ROOT / "equations" / f"{name}.json", {"graph": g, "formula": f})
            joint = ages.group(w @ run(chosen, key, r)) * main["scale"]
            np.testing.assert_allclose(joint, main["predicted"], atol=1e-6)
            refined = ages.group(w @ run(chosen, key, r, 8)) * main["scale"]
            results[name] = row | {
                "validation": float(validation[8:12].mean()),
                "mape": float(error.mean()),
                "fit": float(error[:12].mean()),
                "refinement_max": float(np.max(abs(refined - joint))),
            }
            print(
                name,
                *np.round(
                    [
                        validation[8:12].mean(),
                        error.mean(),
                        main["center"],
                        main["width"],
                        r,
                        *joint[-2:],
                    ],
                    3,
                ),
                flush=True,
            )
    result = {
        "observed": observed.tolist(),
        "plan": sha(ROOT / "plan.json"),
        "fits": results,
    }
    save(ROOT / "locked.json", result)
    return result


if __name__ == "__main__":
    europe()
