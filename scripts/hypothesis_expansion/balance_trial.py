"""Secondary nonlinear-removal experiment. Lock training decisions before issuance."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.latent_predictions import dynamics as dyn
from scripts.latent_predictions import evaluate, fit, forecast, signatures, system

from . import (
    balance,
    balance_models,
    binding,
    decide,
    evidence,
    loss_requests,
    refit,
    score,
)


def source() -> dict:
    return {
        "fit": refit.code(),
        "local": [
            ids.sha(Path(m.__file__))
            for m in (balance, balance_models, loss_requests, evidence, score)
        ],
        "trial": ids.sha(Path(__file__)),
    }


def call(
    obj, cal: dyn.Scale, spec: dict, rows: list | None, params: list | None
) -> dict:
    """Optimize on training rows or issue with fixed parameters."""
    if (rows is None) == (params is None):
        raise ValueError("Exactly one of training rows and fixed parameters required")

    def failed(message, opt=None):
        return {
            "optimum": opt,
            "fitted": {"curves": None, "warnings": [message], "params": params},
        }

    try:
        law = balance_models.construct(
            obj.law, obj.item, obj.events, cal, balance.parse(spec)
        )
    except binding.UnsupportedStart as exc:
        return failed(str(exc))
    opt = None
    if rows is not None:
        opt = fit.optimize(law, max(2, obj.parts // 2), rows, obj.scales)
        if opt["fit_nmse"] is None:
            return failed("fit failure", opt)
        params = opt["params"]
    try:
        result = system.simulate(obj, law, "single", params)
    except ValueError as e:
        if str(e) != "Invalid integration resolution" or obj.parts != 64:
            raise
        return failed("Grid disagreement", opt)
    return {"optimum": opt, "fitted": result}


def run_one(
    parent: Path,
    cache: Path,
    graph: str,
    route: dict,
    task: dict,
    calibration: dict,
    specs: dict,
    context: dict,
    events: list | None,
    params: dict | None,
) -> dict:
    """Cache each graph and law separately. Exclude validation observations."""
    if (events is None) != (params is None):
        raise ValueError("Need schedules and coefficients together")
    if not specs:
        return {}
    training = events is None
    rows = None
    if training:
        text, rows = release.packet(design.ROOT / "compiled" / route["case"])
        if content_hash([text, rows]) != task["binding"]["public"]:
            raise ValueError("Incorrect training data")
        events = [inputs(v) for v in rows]
    elif specs.keys() != params.keys():
        raise ValueError("Different issuance and training rosters")
    obj = system.bind(parent, route, task, events)
    cal = dyn.Scale(**calibration)
    if training and cal != dyn.scale(obj.law, obj.item, rows):
        raise ValueError("Inconsistent scaling")
    out = {}
    for name, spec in sorted(specs.items()):
        values = None if training else params[name]
        key = content_hash(
            [context, graph, route, calibration, events, values, name, spec]
        )
        with _lock(cache / key):
            result = locks.stage(
                cache / key,
                "entry",
                key,
                lambda s=spec, v=values: call(obj, cal, s, rows, v),
            )
        if not training and (
            result["optimum"] is not None or result["fitted"]["params"] != values
        ):
            raise ValueError("Changed parameters at issuance")
        out[name] = result
    return out


def select(metrics: dict, options: dict) -> dict:
    """No reward for a substitute when the fit is numerically tied."""
    base = sorted(signatures.OPERATORS)
    universe = set().union(*options.values())
    if set(base) & universe or set(metrics) != set(base) | universe:
        raise ValueError("Mismatched training and nomination sets")
    groups = {"original": [], **options, "all": sorted(universe)}
    return {k: evidence.choose(metrics, base + v) for k, v in groups.items()}


def load_entries(root: Path, prev: Path, db: dict, plan: str, answer: str | None):
    spec = ids.read(root / "balance_plan.json", plan)
    expected = loss_requests.run(
        root, prev, db[ids.DIGEST], "audit" if answer else "build", plan
    )
    if expected != (answer or plan) or spec["input"] != db[ids.DIGEST]:
        raise ValueError("Wrong nonlinear-balance study")
    raw = ids.read(root / "balance.json", answer)["answers"] if answer else None
    return balance_models.analyze(db, spec["records"], raw)


def train(
    root: Path,
    output: Path,
    prev: Path,
    parent: Path,
    decision: str,
    plan: str,
    answer: str | None,
    workers: int,
):
    control, data = decide.verify(root / "deterministic", prev, decision)
    _, method, routes, old, db, _, _, _, _, obs = data
    study = load_entries(root, prev, db, plan, answer)
    context = {"control": decision, "code": source(), "split": "train"}
    prepared = ids.write(
        output / "study.json", context | {"plan": plan, "answer": answer, **study}
    )
    tasks = {}
    for k, route in routes.items():
        case = route["case"]
        choices = study["roles"][db["mapping"][k]]
        offered = {
            n: study["library"][n] for n in sorted(set().union(*choices.values()))
        }
        tasks[k] = (
            parent,
            root / "balance_cache",
            k,
            route,
            method["tasks"][case],
            old[k][0]["calibration"],
            offered,
        )
    fitted = execute(
        run_one, {k: (*v, context, None, None) for k, v in tasks.items()}, workers
    )
    decisions = {}
    for k, r in routes.items():
        case = r["case"]
        prior = control["rows"][k]
        metrics = {n: prior["metrics"][n] for n in signatures.OPERATORS}
        values = {}
        for n, t in fitted[k].items():
            metrics[n] = evaluate.forecasts(
                method["tasks"][case], t["fitted"], obs[case]
            )
            opt = t["optimum"]
            if opt and opt["fit_nmse"] is not None:
                if opt["params"] != t["fitted"]["params"]:
                    raise ValueError("Missing training coefficients")
                values[n] = opt["params"]
        selected = select(metrics, study["roles"][db["mapping"][k]])
        if prior["selected"]["original"] != selected["original"]:
            raise ValueError("Disagreement over training incumbent")
        decisions[k] = {
            "extra": bool(r["extra"]),
            "metrics": metrics,
            "selected": selected,
            "params": values,
            "fits": content_hash(fitted[k]),
            "calls": {
                n: (t["optimum"] or {}).get("calls", 0) for n, t in fitted[k].items()
            },
        }
    if source() != context["code"]:
        raise ValueError("Study logic changed")
    choices = ids.write(
        output / "decisions.json", {"study": prepared[ids.DIGEST], "rows": decisions}
    )
    return choices, method, tasks


def issue(output: Path, choices: dict, method: dict, tasks: dict, workers: int):
    index, _, events, _ = forecast.schedules(method)
    context = {
        "choice": choices[ids.DIGEST],
        "split": "val",
        "index": index[ids.DIGEST],
    }
    requests = {}
    for k, task in tasks.items():
        values = choices["rows"][k]["params"]
        *args, bank = task
        subset = {n: bank[n] for n in values}
        schedules = events[task[4]["binding"]["public"]]
        requests[k] = (*args, subset, context, schedules, values)
    issued = execute(run_one, requests, workers)
    record = ids.write(
        output / "issued.json",
        context | {"receipts": {k: content_hash(v) for k, v in issued.items()}},
    )
    return record, issued


def run(
    root: Path,
    prev: Path,
    parent: Path,
    decision: str,
    plan: str,
    previous: str,
    old_issued: str,
    workers: int,
    answer: str | None,
) -> str:
    output = root / ("relaxation" if answer else "relaxation_control")
    with _lock(output):
        choices, method, tasks = train(
            root, output, prev, parent, decision, plan, answer, workers
        )
        record, forecasts = issue(output, choices, method, tasks, workers)
        control, base, routes, sources, pins = score.load(
            root / "deterministic", prev, previous, old_issued
        )
        if (
            control[ids.DIGEST] != decision
            or method != base
            or pins[-1] != record["index"]
        ):
            raise ValueError("Mismatched development comparison")
        _, old, obs = sources["val"]
        results = {}
        for k, link in routes.items():
            choice = choices["rows"][k]
            case = link["case"]
            task = method["tasks"][case]
            val = {
                n: evaluate.forecasts(task, v["fitted"], obs[case])
                for n, v in old[k].items()
                if n in signatures.OPERATORS
            }
            for n in choice["calls"]:
                if n in forecasts[k]:
                    val[n] = evaluate.forecasts(
                        task, forecasts[k][n]["fitted"], obs[case]
                    )
                else:
                    val[n] = {"nmse": None, "warnings": ["no training parameters"]}
            selected = choice["selected"]
            results[k] = {
                "validation": val,
                "comparisons": {
                    split: {
                        arm: score.compare(metrics, selected["original"], n)
                        for arm, n in selected.items()
                    }
                    for split, metrics in (("train", choice["metrics"]), ("val", val))
                },
            }
        return ids.write(
            output / "scores.json",
            {
                "issued": record[ids.DIGEST],
                "reference": previous,
                "old": old_issued,
                "rows": results,
            },
        )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "previous", "parent"):
        cli.add_argument(arg, type=Path)
    for arg in ("decision", "plan", "control_issued", "old_issued"):
        cli.add_argument(arg)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--answers")
    a = cli.parse_args()
    print(
        run(
            a.root,
            a.previous,
            a.parent,
            a.decision,
            a.plan,
            a.control_issued,
            a.old_issued,
            a.workers,
            a.answers,
        )
    )
