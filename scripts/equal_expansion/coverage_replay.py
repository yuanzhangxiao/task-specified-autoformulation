"""Reevaluate frozen equations on both schedule sets. No selection or refitting."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import (
    assess,
    breadth_check,
    coverage_join,
    family_space,
    fit,
    menus,
    panel,
    study,
    verify,
)


def _events(i: int, first: dict, second: dict) -> list[dict]:
    """Reconstruct both schedule sets, preserving the original simulator precision."""
    law = panel.draw()[i]
    a = panel.simulate(law, panel.FRESH + i, assess.EVENTS)
    b = panel.simulate(law, breadth_check.NEW + i, breadth_check.EVENTS, order=48)
    if (
        content_hash(a) != first["schedules"]
        or content_hash(b) != second["schedules"]
        or len(a) != len(b)
        or len({content_hash(v["inputs"]) for v in a + b}) != len(a + b)
    ):
        raise ValueError("Different or repeated simulation schedules")
    # Both independent panels start numbering at zero. The direct rollout
    # validator requires unique IDs. No value or time series is changed.
    return [row | {"trajectory_id": f"train_{j:03d}"} for j, row in enumerate(a + b)]


def replay(i: int, first: dict, second: dict, template: dict) -> dict:
    """Replay every exported model with RK4, checking independent quadrature."""
    data = _events(i, first, second)
    actual = np.array([r["targets"]["y"] for r in data])
    sd = first["scale"]
    cache, trials = {}, []
    for j, row in enumerate((first, second)):
        for draw, trial in row["draws"].items():
            for name in menus.METHODS:
                score = trial["scores"][name]
                formula = score["formula"]
                key = content_hash(formula)
                if key not in cache:
                    model = template | {"formula": formula}
                    _, curve = fit.rollout(model, data, sd)
                    independent = verify.integrate(formula, data, panel.positive.RATE)

                    def loss(values, actual=actual, sd=sd):
                        return np.mean(
                            ((values[:, 1:] - actual[:, 1:]) / sd) ** 2, axis=1
                        )

                    nmse = loss(curve)
                    change = float(np.max(abs(nmse - loss(independent))))
                    if change > 1e-5 or not np.isfinite(change):
                        raise ArithmeticError("Integration cross-check failed")
                    cache[key] = {
                        "events": nmse.reshape(2, -1).tolist(),
                        "max_change": change,
                    }
                original = score["events" if j else "event_nmse"]
                np.testing.assert_allclose(
                    cache[key]["events"][j], original, rtol=1e-10, atol=1e-12
                )
                trials.append(
                    {
                        "id": i + 1,
                        "budget": family_space.BUDGETS[j],
                        "draw": draw,
                        "method": name,
                        "formula_sha256": key,
                        **cache[key],
                    }
                )
    return {"trials": trials}


def run(root: Path, folder: Path) -> dict:
    """Keep the additional schedules separate from the original comparison."""
    joined = coverage_join.load(folder)
    a, primary = assess.load(root)
    b, wider = breadth_check.load(root)
    index = sealed_read(folder / "comparison" / "plan.json")
    if index["experiments"][:2] != [a["artifact_sha256"], b["artifact_sha256"]]:
        raise ValueError("Unexpected input for coverage replay")
    template = panel.positive.make("linear")["case"]["spec"]
    path = folder / "replay"
    with _lock(path):
        pin = sealed_write(
            path / "plan.json",
            {
                "joined": joined["artifact_sha256"],
                "script": content_hash(Path(__file__).read_text()),
                "synthetic_only": True,
                "refit": False,
            },
        )["artifact_sha256"]
        rows = []
        for i in range(panel.N):
            key = study.case(i)
            fn = partial(replay, i, primary[key], wider[key], template)
            rows.extend(locks.stage(path, key, pin, fn)["trials"])
        return sealed_write(path / "summary.json", {"plan": pin, "trials": rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    result = run(args.root, args.folder)
    print("trials", len(result["trials"]))
    print("maximum NMSE change", max(r["max_change"] for r in result["trials"]))
