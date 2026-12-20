"""Generate, simulate, and compare balance graphs on training trajectories only."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_training
from scripts.graph_release import locks

from . import conditional, ports, risk, rollout

POLICY = {
    "rate_survivors": 4,
    "free_survivors": 2,
    "projection_calls": 45,
    "simulation_calls": 70,
    "refine_calls": 50,
    "initial_steps": 2,
    "max_steps": 32,
    "resolution_sd": 1.0e-3,
    "min_effect_sd": 1.0e-7,
}


def identity():
    return {
        "policy": POLICY,
        "files": {
            Path(m.__file__).name: content_hash(Path(m.__file__).read_text())
            for m in (ports, conditional, rollout, risk, orion_training, locks)
        }
        | {"balance.py": content_hash(Path(__file__).read_text())},
    }


def _attempt(fn: Callable[[], dict]) -> dict:
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return locks.plain(fn())
    except (ArithmeticError, np.linalg.LinAlgError, RuntimeError) as e:
        return {"failure": type(e).__name__ + " " + str(e)[:180]}


def _check(fit: dict, d: dict, rows: list[dict]) -> dict:
    """Check a self-driven simulation and evaluate the local deletion criterion."""
    g = ports.Graph.restore(fit["graph"])
    events = [inputs(r) for r in rows]
    key = d["target"]
    ys = [ports.series(d, key, r["targets"][key])[1:] for r in rows]
    count = [len(y) for y in ys]
    p = fit["p"]
    params = [p[n] for n in g.parameters()]
    steps = fit["substeps"]
    base = rollout.operator(g, d, events, steps, False)(params)[0]
    while steps * 2 <= POLICY["max_steps"]:
        steps *= 2
        curve, jac = rollout.operator(g, d, events, steps, True)(params)
        drift = float(np.max(np.abs(curve - base)))
        if drift <= POLICY["resolution_sd"]:
            break
        base = curve
    else:
        raise ArithmeticError("No stable step refinement")
    err = curve - np.concatenate(ys)
    loss = [float(np.mean(v * v)) for v in np.split(err, np.cumsum(count)[:-1])]
    deletion = risk.deletion(err, jac, count)
    # Model-based perturbation. Hold supplied auxiliary paths fixed, even if
    # they would also change in a physical intervention. No identification claim.
    effect = {}
    for driver in d["drivers"]:
        absent = []
        for event in events:
            exogenous = event["inputs"] | {
                driver: [d["levels"][driver][0]] * len(event["time"])
            }
            absent.append(event | {"inputs": exogenous})
        zero = rollout.operator(g, d, absent, steps, False)(params)[0]
        effect[driver] = float(np.max(np.abs(zero - curve)))
    issues = []
    if min(effect.values()) <= POLICY["min_effect_sd"]:
        issues.append("no_observable_input_path")
    direct = max(abs(p[f"drive{i}"]) for i in g.supply)
    source = max(
        abs(p.get("source_scale", 0.0)),
        abs(p.get("source_start", 0.0)),
        abs(p.get("renewal", 0.0)),
        *(abs(p[f"source{i}"]) for i in g.production),
    )
    if min(direct, source, p.get("coupling", p.get("exchange_scale"))) <= POLICY[
        "min_effect_sd"
    ] or (g.x is not None and abs(p["source_scale"]) <= POLICY["min_effect_sd"]):
        issues.append("empty_port")
    if g.law != "linear" and abs(p["slope"]) <= POLICY["min_effect_sd"]:
        issues.append("inactive_nonlinearity")
    if not np.isfinite(deletion).all():
        raise ArithmeticError("Nonfinite deletion losses")
    return {
        "checked_steps": steps,
        "max_change_sd": drift,
        "training_nmse": float(np.mean(loss)),
        "event_nmse": loss,
        "driver_effect_sd": effect,
        "cost": g.cost(),
        "deletion": deletion.tolist(),
        "selection_risk": float(np.mean(deletion)),
        "issues": issues,
    }


def _trial(seed: dict, d: dict, rows: list[dict]) -> dict:
    fit = rollout.optimize(
        seed,
        d,
        rows,
        substeps=POLICY["initial_steps"],
        calls=POLICY["simulation_calls"],
    )
    coarse = fit
    if not fit["converged"]:
        candidate = _attempt(
            lambda: rollout.optimize(
                fit, d, rows, substeps=fit["substeps"], calls=POLICY["refine_calls"]
            )
        )
        if "p" in candidate and candidate["objective"] <= fit["objective"]:
            fit = candidate | {
                "simulations": fit["simulations"] + candidate["simulations"],
                "divergences": fit["divergences"] + candidate["divergences"],
            }
    # Each candidate is independently re-integrated. Different resolutions
    # at fixed coefficients must agree before we can use its forecast.
    check = _attempt(lambda: _check(fit, d, rows))
    return {**fit, "first_objective": coarse["objective"], **check}


def _sparse(g: dict):
    return len(set(g["supply"] + g["production"] + g["exchange"])) == (
        len(g["supply"]) + len(g["production"]) + len(g["exchange"])
    )


def _rank(ledger: list[dict]) -> dict:
    usable = [t for t in ledger if "failure" not in t and not t["issues"]]
    groups = {
        "all": usable,
        "linear": [t for t in usable if t["graph"]["law"] == "linear"],
        "no_feedback": [t for t in usable if t["graph"]["law"] != "depletion"],
        "one_port": [t for t in usable if _sparse(t["graph"])],
        "fixed_center": [t for t in usable if not t["graph"]["shifted"]],
        "measured": [
            t
            for t in usable
            if t["graph"]["x"] is not None and t["graph"]["q"] is not None
        ],
    }
    return {k: risk.compare(v) for k, v in groups.items()}


def train(root: Path, contract: dict, rows: list[dict]) -> dict:
    """All stages are keyed to the current fitting rows and numerical method."""
    train_rows = orion_training.public_rows("Public roles", rows)
    d = ports.design(contract, train_rows)
    with _lock(root):
        code = identity()
        source = content_hash([contract, train_rows])
        pin = locks.pin(root, {"input": source}, code)
        rec = conditional.data(d, train_rows)
        screen = locks.stage(
            root, "grid", pin, lambda: {"seeds": conditional.screen(d, rec)}
        )["seeds"]
        selected = conditional.representatives(screen, POLICY["rate_survivors"])
        candidates = []
        for i, seed in enumerate(selected):

            def project(seed=seed):
                return _attempt(
                    lambda: conditional.refine(
                        rec, seed, calls=POLICY["projection_calls"]
                    )
                )

            candidates.append(locks.stage(root, f"project-{i:03d}", pin, project))
        seeds = conditional.representatives(
            [r for r in candidates if "p" in r], POLICY["free_survivors"]
        )
        trials = []
        for i, s in enumerate(seeds):

            def evaluate(s=s):
                return _attempt(lambda: _trial(s, d, train_rows))

            result = locks.stage(root, f"free-{i:03d}", pin, evaluate)
            row = {
                "id": len(trials),
                "seed": content_hash(s),
                "graph": s["graph"],
                **result,
            }
            trials.append(row)
            if "p" in row and row["graph"]["law"] != "linear":
                # A single extra coefficient admits a change in local curvature.
                variant = {
                    "p": row["p"] | {"shift": 0.0},
                    "graph": row["graph"] | {"shifted": True},
                }

                def vary(variant=variant):
                    return _attempt(lambda: _trial(variant, d, train_rows))

                change = locks.stage(root, f"shift-{i:03d}", pin, vary)
                trials.append(
                    {
                        "id": len(trials),
                        "seed": content_hash(variant),
                        "parent": row["id"],
                        "graph": variant["graph"],
                        **change,
                    }
                )
        ranks = _rank(trials)
        if identity() != code or content_hash([contract, train_rows]) != source:
            raise RuntimeError("Method or fitting inputs changed")
        return sealed_write(
            root / "decision.json",
            locks.plain(
                {
                    "plan": pin,
                    "training": source,
                    "design": d,
                    "comparisons": ranks,
                    "screened": len(screen),
                    "refined": len(selected),
                    "roster": trials,
                    "selected": ranks["all"]["chosen"],
                    "scientific_status": "unresolved",
                }
            ),
        )


def predict(result: dict, event: dict, *, trial: int | None = None) -> dict:
    """Refuse to extrapolate an unstable coarse solution as a graph forecast."""
    index = trial if trial is not None else result["selected"]
    if index is None:
        raise ArithmeticError("No qualified graph")
    fit = result["roster"][index]
    if fit["id"] != index or "failure" in fit or fit["issues"]:
        raise ValueError("Unqualified balance graph")
    d = result["design"]
    key = d["target"]
    steps = fit["checked_steps"]
    while steps <= POLICY["max_steps"]:
        probe = fit | {"substeps": steps // 2}
        fine = rollout.precision(probe, d, [event], factor=2)[0]
        coarse = rollout.precision(probe, d, [event])[0]
        err = np.max(np.abs(np.array(fine[key]) - coarse[key])) / d["levels"][key][1]
        if err <= POLICY["resolution_sd"]:
            return fine
        steps *= 2
    raise ArithmeticError("Unresolved forecast resolution")
