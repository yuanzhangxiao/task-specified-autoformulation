"""Verify the coupled Autoformalism equations and freeze geographic forecasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import deg_hybrid_fit as fit
from scripts import deg_hybrid_panel as panel
from scripts.deg_blood import save, sha

af = fit.af
PREVIOUS = af.previous.ROOT / "locked.json"
ROOT = af.ROOT / "verification"
LOCK = ROOT / "predictions.json"
EXTRA = (
    "mutant-power-mixture",
    "linear-baseShare-spread",
    "mutant-mutant-mixture",
    "mutant-baseSweep-mixture",
)


def bands(annual: np.ndarray) -> dict:
    """Project registered incidence into both registries without reading outcomes."""
    if (
        annual.shape != (100,)
        or not np.isfinite(annual).all()
        or annual[25:].min() <= 0
    ):
        raise ValueError("Expected positive annual adult rates")
    return {
        "europe": af.ages.group(annual).tolist(),
        "tails": [float(annual[85:b].mean()) for b in (90, 95, 100)],
        "england": [
            *annual[25:90].reshape(13, 5).mean(axis=1).tolist(),
            float(annual[90:].mean()),
        ],
        "england90_94": float(annual[90:95].mean()),
    }


def replay(row: dict, resolution: int) -> dict:
    """Solve the original joint graph including lesion balance and conversions."""
    z = row["closed"]
    w = af.mix(z["params"])
    graph, formula = af.build(af.Proposal(**row["spec"]), z["params"], z["beta"])
    path = fit.ROOT / row["tag"] / "joint.json"
    if json.loads(path.read_text()) != {"graph": graph, "formula": formula}:
        raise ValueError("Changed joint graph")
    pool, diagnosed, m, q = af.simulate(
        graph, formula, ["lesions", "diagnoses", "q1", "q2"], resolution
    )
    stock = w @ pool[:, ::resolution]
    d = w @ diagnosed[:, ::resolution]
    if (
        pool.min() < -1e-8
        or q.min() < -1e-8
        or (m - q).min() < -1e-8
        or m.max() > 1 + 1e-8
    ):
        raise ArithmeticError("Infeasible cell or lesion trajectory")
    return bands(1e5 * np.diff(d)) | {
        "stock": stock.tolist(),
        "entries": af.ages.group(1e5 * np.diff(stock + d)).tolist(),
        "mutant": (w @ m[:, ::resolution]).tolist(),
        "advanced": (w @ q[:, ::resolution]).tolist(),
        "graph": sha(path),
    }


def project(row: dict) -> dict:
    """Check the fast fit against two resolutions of the independent solver."""
    coarse = replay(row, 16)
    fine = replay(row, 32)
    delta = np.max(abs(np.subtract(coarse["england"], fine["england"])))
    fit_delta = np.max(abs(np.subtract(row["closed"]["predictions"], fine["europe"])))
    if max(delta, fit_delta) > 0.5:
        raise ArithmeticError(f"Unstable forecast {row['tag']}: {delta}, {fit_delta}")
    return fine | {"step_error": float(delta), "fit_error": float(fit_delta)}


def prior() -> dict:
    """Transfer the prior first-event control with its original coefficients."""
    old = af.previous
    z = json.loads(PREVIOUS.read_text())["fits"][old.PRIMARY]["closed"]
    annual = af.mix(z) @ old.run(af.frozen(), "first", z["r"], 32) * z["scale"]
    return bands(annual)


def protocol() -> dict:
    """Fingerprint the model inputs, registry definition and evaluation procedure."""
    return {
        "europe": sha(fit.ROOT / "locked.json"),
        "previous": sha(PREVIOUS),
        "procedure": sha(Path(__file__)),
        "panel_code": sha(Path(panel.__file__)),
        "registry": panel.DIGEST,
        "prior_code": sha(Path(af.previous.__file__)),
        "extra": list(EXTRA),
    }


def freeze() -> dict:
    """Choose representatives using the European screen only, then write a lock."""
    europe = fit.locked()
    tags = set(EXTRA)
    for arm in europe["chosen"].values():
        tags.add(arm["unconstrained"])
        if arm["downturn"]:
            tags.add(arm["downturn"])
    save(ROOT / "protocol.json", protocol())
    preds = {}
    for tag in sorted(tags):
        path = ROOT / f"{tag}.json"
        if not path.exists():
            save(path, project(europe["fits"][tag]))
        preds[tag] = json.loads(path.read_text())
    preds["first-mixture"] = prior()
    data = {"protocol": protocol(), "predictions": preds}
    save(LOCK, data)
    save(ROOT / "receipt.json", {"digest": sha(LOCK)})
    return data


def forecasts() -> dict:
    """Refuse external scoring before a forecast lock or after any changes."""
    if not LOCK.exists() or json.loads((ROOT / "receipt.json").read_text()) != {
        "digest": sha(LOCK)
    }:
        raise ValueError("Frozen forecasts required")
    lock = json.loads(LOCK.read_text())
    if lock["protocol"] != protocol():
        raise ValueError("Mismatched protocol")
    fit.locked()
    return lock["predictions"]


def score(row: dict, cases: np.ndarray, years: np.ndarray) -> dict:
    """Test absolute transfer and a level-only adjustment using England 25-64."""
    r = np.array(row["england"])
    if any(
        a.shape != (14,) or not np.isfinite(a).all() or a.min() <= 0
        for a in (cases, years, r)
    ):
        raise ValueError("Expected 14 positive age groups")
    y = cases * 1e5 / years
    scale = cases[:8].sum() * 1e5 / (years[:8] @ r[:8])

    def err(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(abs(a / b - 1)) * 100)

    return {
        "scale": float(scale),
        "direct65": err(r[8:], y[8:]),
        "adjusted65": err(scale * r[8:], y[8:]),
        "direct85": err(r[12:], y[12:]),
        "adjusted85": err(scale * r[12:], y[12:]),
        "anchored85": err(r[12:] * y[11] / r[11], y[12:]),
        "relative_to_80": (r[12:] / r[11]).tolist(),
        "sensitivity90": row["england90_94"] / r[11],
        "adjusted": (r * scale).tolist(),
    }


def evaluate() -> dict:
    """Score all locked forecasts, including simple carry-forward references."""
    preds = forecasts()
    df = panel.load()
    y = df.rate.to_numpy()
    scores = {
        t: score(row, df.cases.to_numpy(), df.py.to_numpy()) for t, row in preds.items()
    }
    result = {
        "receipt": sha(LOCK),
        "observed": y.tolist(),
        "scores": scores,
        "carry64_to65": float(np.mean(abs(y[7] / y[8:] - 1)) * 100),
        "carry84_to85": float(np.mean(abs(y[11] / y[12:] - 1)) * 100),
    }
    save(ROOT / "transfer.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "evaluate"))
    if p.parse_args().mode == "freeze":
        print(len(freeze()["predictions"]), sha(LOCK))
    else:
        print(len(evaluate()["scores"]), sha(ROOT / "transfer.json"))
