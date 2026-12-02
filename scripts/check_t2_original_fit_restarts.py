"""Test whether restarts improve the exact original joint objective of routed T2."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_conditional_insulin_fit as study

prior = study.prior
FACTORS = {"continue": 1.0, "half_times": 0.5, "double_times": 2.0}


def starting_point(ep: dict, factor: float) -> dict:
    """Perturb two time scales within their original bounds."""
    if factor not in FACTORS.values() or (ep["family"], ep["mode"]) != (
        "secretion",
        "routed",
    ):
        raise ValueError("Require the registered original model and start")
    params = ep["parameters"].copy()
    spec = prior.engine.base.parameter_spec(ep["family"])
    for k in ("log_tau_insulin", "log_tau_delay"):
        lo, hi = spec[k][1:]
        params[k] = float(np.clip(params[k] + np.log(factor), lo, hi))
    return {k: v for k, v in ep.items() if k != "mode"} | {"parameters": params}


def restart_fold(
    fold: str, *, root: Path, source: Path, rows: dict, plan: dict
) -> dict:
    """Evaluate the archived objective and independently rerun each continuation."""
    split = plan["panels"][fold]
    d, rec = study.parent_for(source, fold, plan["prior_decisions"][fold], split)
    ep = rec["value"]
    train = [rows[i] for i in split["fit_ids"]]
    end = {}
    for key, factor in FACTORS.items():
        start = starting_point(ep, factor)
        sig = {
            "plan": plan["artifact_sha256"],
            "parent": rec["artifact_sha256"],
            "start": key,
        }
        receipt = study.cached(
            root / "original-fits" / fold / f"{key}.json",
            sig,
            lambda start=start: prior.engine.fit(
                start, train, "routed", budget=plan["budget_per_start"]
            ),
        )
        model = receipt["value"]
        if key == "continue":
            np.testing.assert_allclose(
                model["start_objective"], ep["objective"], rtol=1e-11, atol=1e-13
            )
        replay = prior.engine.fit(starting_point(model, 1), train, "routed", budget=1)
        np.testing.assert_allclose(
            replay["objective"], model["objective"], rtol=1e-11, atol=1e-13
        )
        end[key] = {
            k: model[k] for k in ("objective", "start_objective", "nfev", "status")
        }
        end[key]["endpoint"] = receipt["artifact_sha256"]
    values = {"archived": ep["objective"]} | {
        k: row["objective"] for k, row in end.items()
    }
    winner = min(values, key=values.get)
    return sealed_write(
        root / "original-decisions" / f"{fold}.json",
        {
            "fold": fold,
            "plan": plan["artifact_sha256"],
            "parent": rec["artifact_sha256"],
            "archived": ep["objective"],
            "starts": end,
            "winner": winner,
            "best": values[winner],
            "variances": d["variances"],
            "improvement_pct": 100 * (1 - values[winner] / values["archived"]),
        },
    )


def run(root: Path, source: Path = prior.DEFAULT, *, workers: int = 4) -> dict:
    """Score each training-loss winner on omitted events after locking the fits."""
    rows = prior.primary.prior.base.load_rows()
    parent, choices = study.source_plan(source, rows)
    plan = sealed_write(
        root / "original-plan.json",
        {
            "prior_plan": parent["artifact_sha256"],
            "prior_decisions": choices["decisions"],
            "panels": parent["panels"],
            "starts": FACTORS,
            "budget_per_start": 1200,
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    folds = list(plan["panels"])
    fit = partial(restart_fold, root=root, source=source, rows=rows, plan=plan)
    if workers == 1:
        decisions = {f: fit(f) for f in folds}
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            decisions = dict(zip(folds, pool.map(fit, folds), strict=True))
    lock = sealed_write(
        root / "original-choices.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {f: d["artifact_sha256"] for f, d in decisions.items()},
        },
    )
    events = {}
    for f, dec in decisions.items():
        w = dec["winner"]
        parent_rec = sealed_read(source / "fits" / f / f"{study.ARM}.json")
        if parent_rec["artifact_sha256"] != dec["parent"]:
            raise ValueError("Original fit changed")
        win = parent_rec
        if w != "archived":
            win = sealed_read(root / "original-fits" / f / f"{w}.json")
            if win["artifact_sha256"] != dec["starts"][w]["endpoint"]:
                raise ValueError("Winning fit changed")
        for i in plan["panels"][f]["assessment_ids"]:
            events[i] = {}
            for label, ep in (
                ("archived", parent_rec["value"]),
                ("best", win["value"]),
            ):
                pred = prior.predict(study.ARM, ep, rows[i])
                m = prior.scores.measure(rows[i], pred, dec["variances"])
                events[i][label] = study.details(m, "simulated")
    return sealed_write(
        root / "original-restarts.json",
        {
            "choices": lock["artifact_sha256"],
            "source_plan": parent["artifact_sha256"],
            "decisions": decisions,
            "omitted": events,
            "used_official_data": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=study.DEFAULT)
    parser.add_argument("--source", type=Path, default=prior.DEFAULT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    print(run(args.output, args.source, workers=args.workers)["artifact_sha256"])
