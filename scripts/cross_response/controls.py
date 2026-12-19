"""Synthetic transfer checks with supplied, deliberately misspecified parents.

Construct observations analytically under linearly interpolated inputs. Only the
fitting subset reaches the repair algorithm. One driver acts through a memory
in the second system. Fit no benchmark observations in this script.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import (
    candidate_fitting as fitting,
)
from autoformalism.research import (
    integrated_forecast as forecast,
)
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import audit, measure, policy, structure


def _area(t, u):
    return np.r_[0.0, np.cumsum(0.5 * (u[1:] + u[:-1]) * np.diff(t))]


def exact(t, u, tau: float):
    """Integral of a filtered piecewise linear signal, at its knots."""
    raw = _area(t, u)
    if tau == 0:
        return raw
    z = [u[0]]
    for left, right, dt in zip(u[:-1], u[1:], np.diff(t), strict=True):
        slope = (right - left) / dt
        z.append(right - tau * slope + (z[-1] - left + tau * slope) * np.exp(-dt / tau))
    return raw - tau * (np.array(z) - z[0])


def signal(t, delay=4.0, width=2.0, power=1.0):
    return power * np.interp(
        t,
        delay + width * np.arange(7) / 2,
        [0.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0],
        left=0.0,
        right=0.0,
    )


def fixture(tau: float, *, rescale=False, correct=False, confounded=False):
    """Return an incumbent, six fitting records and four new schedules."""
    y, b, d, u = (
        ("R", "Q", "v", "w")
        if rescale
        else ("displacement", "indicator", "drift", "force")
    )
    sy, st = (25.0, 60.0) if rescale else (1.0, 1.0)
    names = sorted([y, b])
    drivers = sorted([d, u])
    c = {
        "mode": "system",
        "targets": names,
        "external_inputs": drivers,
        "required_inputs": drivers,
        "auxiliaries": ["proxy"] if confounded else [],
        "directions": [],
        "requirements": [],
        "required_paths": [],
        "target_domains": dict.fromkeys(names, "positive"),
        "initialization_mode": "common_hidden_preparation",
        "descriptions": {i: i for i in [*names, *drivers]},
    }
    g = {
        "variable_types": dict.fromkeys(names, "differential"),
        "initializers": {n: {"mode": "observed_initial", "channel": n} for n in names},
        "sources": {y: drivers, b: [u]},
    }
    parameters = {
        "g": (-1.0 if correct else 1.0) * 0.28 * sy / st,
        "k": sy / st,
        "j": 1.0 / st,
    }
    f = {
        "equations": {y: f"k*{d}+g*{u}", b: f"j*{u}"},
        "initializers": {},
        "parameters": parameters,
    }
    spec = {
        "family": "linear",
        "formula": f,
        "graph": g,
        "evidence": {"assignments": []},
    }
    t = np.arange(97) * 0.25

    def event(j, trend, act):
        base = trend * (1 + 0.15 * np.sin(0.5 * t))
        return {
            "trajectory_id": f"train_{j}",
            "time": (t * st).tolist(),
            "inputs": {d: base.tolist(), u: act.tolist()},
            "auxiliaries": {"proxy": act.tolist()} if confounded else {},
            "covariates": {},
            "targets": {
                b: (5 + _area(t, act)).tolist(),
                y: (sy * (5 + _area(t, base) - 0.28 * exact(t, act, tau))).tolist(),
            },
        }

    train = [
        event(i, x, np.zeros_like(t))
        for i, x in enumerate((0.24, 0.36, 0.48, 0.6, 0.72))
    ]
    train.append(event(5, 0.48, signal(t)))
    new = [event(6, 0.48, np.zeros_like(t))]
    for j, (delay, width, amplitude) in enumerate(
        [(6.0, 2.0, 1.0), (3.0, 2.0, 1.5), (5.0, 1.0, -0.8), (2.0, 3.0, 0.7)], 7
    ):
        new.append(event(j, 0.48, signal(t, delay, width, amplitude)))
    engine = fitting._Engine(c, spec, train, fitting.analyze_support(c, spec, train), 0)
    fit, _ = engine.replay({"parameters": parameters})
    layout = {k: sorted(v) for k, v in forecast.inputs(train[0]).items() if k != "time"}
    model = {
        "status": "selected",
        "contract": c,
        "fit": fit,
        "spec": spec,
        "layout": layout,
        "id": "supplied",
        "guarded": True,
        "pin": content_hash(train),
    }
    model["artifact_sha256"] = content_hash(model)
    structure.verify(model)
    return model, train, new


def challenge(model, events):
    """Issue held-schedule forecasts before comparing either target."""
    pred = forecast.predict(model, [forecast.inputs(r) for r in events])
    curves = [
        {
            "trajectory_id": r["trajectory_id"],
            "time": r["time"],
            "observed": r["targets"],
            "predicted": forecasted,
        }
        for r, forecasted in zip(events, pred, strict=True)
    ]
    ref = measure.describe(
        model["contract"], events, {"curves": curves}, model["fit"]["scales"]
    )
    pairs = [
        q
        for q in ref["contrasts"]["pairs"]
        if events[0]["trajectory_id"] in (q["off"], q["on"])
    ]
    return {
        "nmse": ref["nmse"],
        "per_target": ref["per_target"],
        "contrasts": pairs,
        "passed": sum(q["resolved"] for q in pairs),
        "expected": len(pairs),
    }


def run(root: Path):
    designs = {
        "positive_parent": (0.0, {"correct": True}),
        "confounded": (0.0, {"confounded": True}),
        "gain": (0.0, {}),
        "rescaled_gain": (0.0, {"rescale": True}),
        "memory": (4.0, {}),
        "rescaled_memory": (4.0, {"rescale": True}),
    }
    with _lock(root):
        pin = locks.pin(
            root,
            locks.plain(designs),
            {
                "search": policy.implementation(),
                "controls": content_hash(Path(__file__).read_text()),
            },
        )
        decisions = {}
        for label, (tau, options) in designs.items():
            m, rows, _ = fixture(tau, **options)
            base = audit.finding(m, rows)
            folder = root / label
            folder.mkdir(exist_ok=True)
            scope = content_hash([pin, label, m, rows])
            result = policy.experiment(folder, scope, m, rows)
            decisions[label] = result
            print(
                label,
                result["decision"],
                result.get("winners", {}).get("selected"),
                base["nmse"],
                flush=True,
            )
        sealed = sealed_write(
            root / "decisions.json", {"plan": pin, "results": decisions}
        )
        scores = {}
        for label, (tau, options) in designs.items():
            m, _, held = fixture(tau, **options)
            q = policy.candidate(decisions[label])
            selected = q["model"] if q else m
            scores[label] = {
                "before": challenge(m, held),
                "after": challenge(selected, held),
                "selected": q["id"] if q else None,
                "decision": decisions[label]["decision"],
            }
        return sealed_write(
            root / "summary.json",
            {"decisions": sealed["artifact_sha256"], "scores": scores},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    print(run(args.root)["artifact_sha256"])
