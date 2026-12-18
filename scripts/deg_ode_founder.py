"""Deterministic extinction probabilities for one tagged founder, no new hits."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autoformalism.research import trajectory_function_fitting as af
from scripts import deg_finite as d2
from scripts import deg_finite_study as study
from scripts import deg_simulation as sim
from scripts.deg_blood import save, sha

ROOT = Path("output/deg-study/ode-founder")
AGES = (1, 10, 100)
SCHEME = "reproductive-lag"
GRAPH = {
    "variable_types": {"q": "differential"},
    "sources": {"q": ["birth", "death", "q"]},
    "initializers": {"q": {"mode": "shared_parameter"}},
}
FORMULA = {
    "equations": {"q": "(1-q)*(death-birth*q)"},
    "initializers": {"q": "0"},
    "parameters": {},
}


def rates(model: sim.Scenario, years: int) -> np.ndarray:
    """Match the first two weekly offspring moments in the rare-lineage limit."""
    if model.mutation or years < 1:
        raise ValueError("Require no recurrent hits and a positive duration")
    cap, growth, _, variance, advantage = d2.coefficients(model, SCHEME, years).T
    prior = np.r_[model.initial, cap[:-1]]
    mean = np.minimum(1 + growth, cap / prior * (1 + advantage))
    r = np.log(mean)
    intensity = variance * np.divide(
        r, mean * (mean - 1), out=np.ones_like(r), where=mean != 1
    )
    if not np.isfinite(intensity).all() or (intensity < np.abs(r)).any():
        raise ValueError("Weekly moments incompatible with birth and death rates")
    return np.stack([intensity + r, intensity - r]) / 2


def backward(schedule: np.ndarray, substeps: int = 8) -> float:
    """Solve from horizon to birth, holding the two rates constant each week."""
    if (
        schedule.ndim != 2
        or schedule.shape[0] != 2
        or not schedule.size
        or not np.isfinite(schedule).all()
        or schedule.min() < 0
        or substeps < 1
    ):
        raise ValueError("Need finite nonnegative weekly rates and positive steps")
    formula = af.validate_formula(GRAPH, FORMULA)
    engine = af._Rollout(GRAPH, formula, ["q"], substeps)
    inputs = dict(zip(("birth", "death"), schedule, strict=True))
    u = np.stack([inputs[k][::-1] for k in engine.forcings])
    n = u.shape[1]
    # Identical left and right forcings give the correct discontinuous schedule.
    path = engine.step.mapaccum(n)(
        engine.initialize([], []), engine.ca.DM.zeros(0, n), u, u, 1.0
    )
    q = np.asarray(path)
    if not np.isfinite(q).all() or q.min() < 0 or q.max() > 1:
        raise ArithmeticError("Extinction probability outside [0, 1]")
    return float(q[0, -1])


def forecast(model: sim.Scenario) -> dict:
    """Predict three endpoint probabilities independently of the simulated losses."""
    schedule = rates(model, max(AGES))
    result = {}
    previous = 0.0
    for age in AGES:
        prefix = schedule[:, : age * sim.WEEKS]
        q = backward(prefix)
        delta = abs(q - backward(prefix, 4))
        if delta > 1e-6 or q < previous:
            raise ArithmeticError("Unresolved integration or decreasing loss")
        result[str(age)] = {"probability": q, "step_change": delta}
        previous = q
    return result


def run(root: Path, metrics: Path) -> dict:
    """Freeze each model forecast before attaching the prior simulation results."""
    design = {
        "scheme": SCHEME,
        "assay": [asdict(m) for m in study.ASSAY],
        "ages": list(AGES),
        "graph": GRAPH,
        "formula": af.validate_formula(GRAPH, FORMULA),
        "versions": {key: version(key) for key in ("casadi", "numpy", "scipy")},
        "code": {
            p.name: sha(p)
            for p in map(
                Path,
                (__file__, sim.__file__, d2.__file__, af.__file__, study.__file__),
            )
        },
    }
    save(root / "design.json", design)
    predictions = {}
    for case in study.ASSAY:
        path = root / f"{case.name}.json"
        if not path.exists():
            save(path, forecast(case))
        predictions[case.name] = json.loads(path.read_text())
    save(root / "locked.json", predictions)
    save(root / "comparison.json", {"metrics": sha(metrics)})
    old = json.loads(metrics.read_text())
    if old["projection"] != SCHEME:
        raise ValueError("Unexpected D2 scheme")
    results = {}
    for name, predictions_at_age in predictions.items():
        rows = results[name] = {}
        for year, pred in predictions_at_age.items():
            full = old["founder_reference"][name][year]
            counts = old["founder"][name][year]
            if full["n"] != 500 or counts["n"] != 2048:
                raise ValueError("Unexpected reference sample size")
            rows[year] = {
                **pred,
                "full": full["probability"],
                "full_interval": full["interval"],
                "d2": counts["probability"],
                "error_pp": 100 * (pred["probability"] - full["probability"]),
            }
    save(root / "results.json", results)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--metrics", type=Path, default=study.ROOT / "metrics.json")
    args = cli.parse_args()
    print(json.dumps(run(args.root, args.metrics), indent=2))
