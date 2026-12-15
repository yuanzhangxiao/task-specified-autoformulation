"""Checkpointed development, locked forecasts and scoring for grouped rates."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autoformalism.research import grouped_incidence, trajectory_function_fitting
from autoformalism.research import grouped_rate_revision as gr
from autoformalism.research import public_age_ode as ode
from autoformalism.research import readout_discovery as rd
from autoformalism.staged_topology import content_hash
from scripts import fit_public_age_proposals as prior
from scripts import prompt_20b_transport as api
from scripts import public_age_proposals as study


def _attempt(action):
    try:
        return action()
    except gr.REJECT as exc:
        return {"reason": str(exc)}


def _directions(spec):
    """Enumerate one local edit, optionally crossed with an output addition."""
    directions = {}
    for k, shape in gr.shapes(spec).items():
        for t in ("none", "1", "A", "B"):
            name = "parent" if k == "original" and t == "none" else f"{k}_{t}"
            directions[name] = shape | {
                "term": t,
                "cost": int(t != "none") + int(k != "original"),
            }
    return directions


def _joint(direction, pair, train, stop):
    spec = direction["spec"]
    fit = gr.joint(spec, pair, direction["term"], train, study.PLAN)
    return gr.score(spec, pair, fit, train, stop)


def _search(spec, pair, training, fit):
    params = fit["params"]
    grid = np.geomspace(0.10, (training.start + len(training.cases)) / 20, 25)
    rows = []
    for lag in (None, 0, 1):
        for tau in [None] if lag is None else grid.tolist():
            try:
                rows.extend(
                    gr.fixed_slice(spec, params, pair, training, lag, tau, gr.menu())
                )
            except gr.REJECT as exc:
                rows.extend(
                    {
                        "status": "unresolved",
                        "reason": str(exc),
                        "lag": lag,
                        "tau": tau,
                        "terms": t,
                    }
                    for t in gr.menu()
                )
    return {"attempts": rows, "nominee": gr.nominate(rows)}


def develop(spec: dict, data, root: Path, identity: str) -> dict:
    """Only the ten development groups are available to revision decisions."""
    if data.start != 5 or len(data.cases) != 10:
        raise ValueError("Expected ages 25 through 74 only")
    pair = gr.factors(spec)
    edits = _directions(spec)
    train, select = data.subset(0, 8), data.subset(8, 10)

    def store(label, action):
        return prior._checkpoint(
            root / f"{label}.json", content_hash([identity, label]), action
        )

    def run_joint(label):
        change = edits[label]

        def fit():
            return _attempt(lambda: _joint(change, pair, train, 15))

        r = store(label, fit)
        return {
            **r,
            "cost": change["cost"],
            "edit": change["edit"],
            "term": change["term"],
        }

    parent = run_joint("parent")
    parent["selection"] = ode.score(select, parent["forecast"])
    trigger = gr._trigger(train, parent["forecast"])
    rows = {}
    if trigger:
        screen = store("screen", lambda: _search(spec, pair, train, parent["estimate"]))
        fixed = screen["nominee"]
        if fixed:
            rows["fixed"] = _attempt(
                lambda: gr.fixed_forecast(spec, pair, fixed, train, 15)
            ) | {"cost": fixed["cost"], "fixed": fixed}
        for label in edits:
            if label != "parent":
                rows[label] = run_joint(label)
        for row in rows.values():
            if "forecast" in row:
                row["selection"] = ode.score(select, row["forecast"])
            row["reasons"] = gr.reasons(row, parent)
    selected = {"overall": gr.choose(rows, parent)}
    for arm in ("fixed", "joint"):
        selected[arm] = gr.choose(
            {k: v for k, v in rows.items() if (k == "fixed") == (arm == "fixed")},
            parent,
        )
    result = {
        "parent": parent,
        "rows": rows,
        "selected": selected,
        "trigger": trigger,
        "factors": pair,
    }
    prior._save_once(root / "decision.json", result)
    return result


def lock(spec, train, decision, root, identity):
    """Refit winners, preserving the parent as fallback. No evaluation counts here."""
    pair = decision["factors"]
    edits = _directions(spec)

    def fit(name, data, stop):
        if name != "fixed":
            return _joint(edits[name], pair, data, stop)
        fixed = decision["rows"]["fixed"]["fixed"]
        parent = ode.fit(spec, data, study.PLAN)
        [trial] = gr.fixed_slice(
            spec,
            parent["params"],
            pair,
            data,
            fixed["lag"],
            fixed["tau"],
            [fixed["terms"]],
        )
        return gr.fixed_forecast(spec, pair, trial, data, stop)

    def checkpoint(name, end, stop):
        return prior._checkpoint(
            root / f"{name}-{end}.json",
            content_hash([identity, name, end, stop]),
            lambda: _attempt(lambda: fit(name, train.subset(0, end), stop)),
        )

    names = {"parent", *decision["selected"].values()}
    predictions = {name: checkpoint(name, 10, 17) for name in sorted(names)}
    if "forecast" not in predictions["parent"]:
        raise ArithmeticError("Parent refit unresolved")
    chosen = {
        k: (v if "forecast" in predictions[v] else "parent")
        for k, v in decision["selected"].items()
    }
    result = {"forecasts": predictions, "selected": chosen}
    prior._save_once(root / "locked.json", result)
    checks = {}
    for name in sorted(names):
        checks[name] = {}
        for end in [6, 7]:
            pred = checkpoint(name, end, 5 + end + 2)
            checks[name][str(end)] = (
                ode.score(train.subset(end, end + 2), pred["forecast"])
                if "forecast" in pred
                else pred
            )
    prior._save_once(root / "stability.json", checks)
    return result


def experiment(data, reply, root: Path, *, evaluate=False):
    """Use a fresh parsed proposal only. Do not load any previous fits or curves."""
    spec = ode.specification(reply)
    files = [
        __file__,
        gr.__file__,
        ode.__file__,
        study.__file__,
        prior.__file__,
        rd.__file__,
        grouped_incidence.__file__,
        trajectory_function_fitting.__file__,
    ]
    dev = data.subset(0, 10)
    policy = {
        "source": {
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in files
        },
        "versions": {k: version(k) for k in ("casadi", "numpy", "scipy")},
        "development": content_hash(
            [dev.cases.tolist(), dev.exposure.tolist(), dev.start]
        ),
        "settings": study.PLAN,
        "parent": spec,
    }
    identity = content_hash(policy)
    prior._save_once(root / "policy.json", policy)
    decision = develop(spec, dev, root / "development", identity)
    locked = lock(spec, dev, decision, root / "final", identity)
    if evaluate:
        scored = {
            k: ode.score(data.subset(10, 12), v["forecast"])
            for k, v in locked["forecasts"].items()
            if "forecast" in v
        }
        prior._save_once(
            root / "evaluation.json",
            {
                "locked": content_hash(locked),
                "scores": scored,
                "data": content_hash([data.cases.tolist(), data.exposure.tolist()]),
            },
        )
    return locked["selected"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--label", default="p08")
    cli.add_argument("--evaluate", action="store_true")
    args = cli.parse_args()
    reply = api.responses(args.source / "batch")[args.label]
    print(
        experiment(
            study.counts(args.source / "counts.tsv"),
            reply,
            args.root,
            evaluate=args.evaluate,
        )
    )


if __name__ == "__main__":
    main()
