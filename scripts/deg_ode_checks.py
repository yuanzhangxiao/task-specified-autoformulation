"""Locked ODE challenge, retrospective diagnostic comparisons, and D2 benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts import deg_finite_metrics as metrics
from scripts import deg_ode_family as family
from scripts import deg_ode_reference as data
from scripts import deg_ode_search as search
from scripts import deg_reduction as old
from scripts import deg_simulation as sim
from scripts.deg_blood import save, sha

ROOT = data.ROOT / "evaluation"


def stochastic(c: sim.Scenario) -> np.ndarray:
    """D2 comparator. Reuse its independent, hash-checked draw batches."""
    blocks = [
        search.past.batch(ROOT, "ode-challenge", "reproductive-lag", c, i)
        for i in range(4)
    ]
    return old.fractions({c.name: np.concatenate(blocks)}, (c,))[0].mean(0)


def summary(truth: np.ndarray, pred: np.ndarray, cases: tuple) -> dict:
    """Threshold crossings, worst discrepancy and simulation sampling error."""
    ref = truth.mean(1)
    if ref.shape != pred.shape or len(cases) != len(pred):
        raise ValueError("Incompatible populations")
    details = {}
    for case, x, y in zip(cases, ref, pred, strict=True):
        info = {
            "rmse": search.rmse(x, y),
            "reference": old.timing(x),
            "ode": old.timing(y),
            "last_reference": x[-1].tolist(),
            "last_ode": y[-1].tolist(),
        }
        if case.name == "shift50":
            info.update(
                reference_extrema=metrics.early(x), ode_extrema=metrics.early(y)
            )
        details[case.name] = info
    i, t, k = np.unravel_index(abs(ref - pred).argmax(), ref.shape)
    return {
        "settings": details,
        "rmse": search.rmse(ref, pred),
        "sampling_rms": float(
            100 * np.sqrt(truth.var(1, ddof=1).mean() / truth.shape[1])
        ),
        "worst": {
            "case": cases[i].name,
            "age": int(t),
            "drivers": int(k) + 1,
            "reference": float(ref[i, t, k]),
            "prediction": float(pred[i, t, k]),
        },
    }


def run() -> dict:
    """Keep the primary new settings distinct from earlier, previously seen data."""
    chosen = search.locked()
    spec = family.Proposal(**chosen["spec"])
    params = chosen["params"]
    path = sim.ROOT / "locked.json"
    if sha(path) != metrics.D_LOCK:
        raise ValueError("Changed baseline")
    locked = json.loads(path.read_text())
    cases = data.PANELS["challenge"]
    files = [
        Path(__file__),
        search.ROOT / "locked.json",
        Path(old.__file__),
        *[data.path("challenge", c) for c in cases],
    ]
    save(
        ROOT / "plan.json",
        {
            "inputs": {p.name: sha(p) for p in files},
            "report": "mean fraction RMSE and first 10 percent crossings",
        },
    )
    model = search.predict(spec, params, cases)
    high = search.predict(spec, params, cases, 8)
    baseline = old.forecast(cases, locked["models"][locked["winner"]])
    random = np.stack([stochastic(c) for c in cases])
    save(
        ROOT / "forecasts.json",
        {
            "ode": model.tolist(),
            "earlier": baseline.tolist(),
            "stochastic": random.tolist(),
            "refined": high.tolist(),
        },
    )
    target = np.stack([data.read("challenge", c) for c in cases])
    challenge = summary(target, model, cases)
    challenge["refinement_max_pp"] = float(100 * np.max(abs(model - high)))
    for name, y in (("previous", baseline), ("d2", random)):
        challenge[name] = search.rmse(target.mean(1), y)
    results = {"challenge": challenge}
    for split in ("test", "fresh"):
        settings = search.past.SETTINGS[split]
        if split == "test":
            truth = search.past.original(split)
        else:
            truth = old.fractions(search.past.reference(search.past.ROOT), settings)
        pred = search.predict(spec, params, settings)
        results[split] = summary(truth, pred, settings)
    save(ROOT / "scores.json", results)
    return results


if __name__ == "__main__":
    print(run()["challenge"]["rmse"])
