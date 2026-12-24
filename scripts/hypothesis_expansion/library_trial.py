"""Fit at most one law per new hypothesis, then issue, then score all choices."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.latent_predictions import evaluate, forecast, signatures

from . import balance_trial as bt
from . import decide, issue, matched, refit, score, shortlist


def versions() -> dict:
    """Pin the protocol, chooser, fitting and issuing code as well as the data."""
    return {
        "fit": bt.source(),
        "logic": [
            ids.sha(Path(m.__file__)) for m in (matched, shortlist, issue, decide)
        ],
        "protocol": ids.sha(
            Path(__file__).resolve().parents[2]
            / "docs/PHASE_C_HYPOTHESIS_EXPANSION_FORECAST.md"
        ),
        "pipeline": ids.sha(Path(__file__)),
    }


def preparation(root: Path, reference: dict, db: dict, pairs: str, study: str):
    """Extract only original answers and compatible laws, ignoring all scores."""
    m = ids.read(root / "matched.json", pairs)
    loss = ids.read(root / "relaxation/study.json", study)
    batch = ids.read(root / "comparison.json", m["responses"])
    mapping = ids.read(root / "comparison_plan.json", batch["plan"])["mapping"]
    control = ids.read(root / "deterministic/decisions.json", loss["control"])
    if (
        m["source"] != ids.sha(Path(matched.__file__))
        or mapping != db["mapping"]
        or control["prior"] != reference["prior"]
    ):
        raise ValueError("Mismatched responses or source")
    if loss["code"] != bt.source() or loss["split"] != "train":
        raise ValueError("Nonlinear training plan changed")
    context = {k: loss[k] for k in ("control", "code", "split")}
    fields = ("role", "mode", "arm", "prior", "pair", "seed")
    raw = [{k: row[k] for k in fields} for row in m["rows"]]
    return shortlist.assign(db, loss, raw), context


def attempt(
    parent: Path,
    root: Path,
    graph: str,
    link: dict,
    task: dict,
    setup: dict,
    specs: dict,
    context: dict,
    delivery: tuple | None,
):
    """Reuse only identical fit plans. Issuance has no access to held-out answers."""
    cal = setup["calibration"]
    simple = {n: v for n, v in specs.items() if "loss" not in v}
    nonlinear = {n: v for n, v in specs.items() if "loss" in v}
    keys = {
        n: refit.cache_key(graph, setup[ids.DIGEST], v, n, refit.code())
        for n, v in simple.items()
    }
    if delivery is None:
        events = values = None
        cache = root / "train_cache"
        refs = refit.one(parent, cache, link, task, cal, keys, simple)
        results = {
            n: ids.read(cache / keys[n] / "fit.json", digest)["value"]
            for n, digest in refs.items()
        }
    else:
        events, params = delivery
        if params.keys() != specs.keys():
            raise ValueError("Different forecast roster")
        values = {n: params[n] for n in nonlinear}
        cache = root / "val_cache"
        entries = {
            n: {
                "params": params[n],
                "spec": s,
                "key": content_hash(
                    [
                        keys[n],
                        context["index"],
                        events,
                        params[n],
                        ids.sha(Path(issue.__file__)),
                    ]
                ),
            }
            for n, s in simple.items()
        }
        refs = issue.one(parent, cache, link, task, events, cal, entries)
        results = {
            n: {
                "fitted": ids.read(cache / entries[n]["key"] / "issued.json", digest)[
                    "value"
                ]
            }
            for n, digest in refs.items()
        }
    results.update(
        bt.run_one(
            parent,
            root / "balance_cache",
            graph,
            link,
            task,
            cal,
            nonlinear,
            context,
            events,
            values,
        )
    )
    if specs.keys() != results.keys() or (
        delivery is not None
        and any(r["fitted"]["params"] != params[n] for n, r in results.items())
    ):
        raise ValueError("Forecast roster or coefficients changed")
    return results


def summarize_fit(
    task: dict,
    observations: list,
    results: dict,
    prior: dict,
    options: list,
    extra: bool,
) -> dict:
    """Pick among the two offers with and without a fallback incumbent."""
    metrics = {k: prior["metrics"][k] for k in signatures.OPERATORS}
    params = {}
    for n, v in results.items():
        metrics[n] = evaluate.forecasts(task, v["fitted"], observations)
        opt = v["optimum"]
        if opt and opt["fit_nmse"] is not None:
            if opt["params"] != v["fitted"]["params"]:
                raise ValueError("Nonreproducible parameters")
            params[n] = opt["params"]
    return {
        "train": metrics,
        "choices": shortlist.select(options, metrics, prior["selected"]["original"]),
        "extra": extra,
        "params": params,
        "fits": content_hash(results),
        "calls": {n: (v["optimum"] or {}).get("calls", 0) for n, v in results.items()},
    }


def solve(
    root: Path,
    out: Path,
    parent: Path,
    ref: dict,
    data: tuple,
    plan: dict,
    workers: int,
):
    """Lock training decisions before issuing any forecasts."""
    _, method, links, old, db, _, _, _, _, obs = data
    tasks, options = {}, {}
    bank = plan["library"]
    support = {}
    for k, link in links.items():
        options[k] = plan["groups"][db["mapping"][k]]
        chosen = {n for row in options[k] for n in row["slots"] if n in bank}
        support[k] = {n: bank[n] for n in sorted(chosen)}
        tasks[k] = (parent, root, k, link, method["tasks"][link["case"]], old[k][0])
    fitted = execute(
        attempt,
        {k: (*args, support[k], plan["context"], None) for k, args in tasks.items()},
        workers,
    )
    decisions = {}
    for k, link in links.items():
        case = link["case"]
        decisions[k] = summarize_fit(
            method["tasks"][case],
            obs[case],
            fitted[k],
            ref["rows"][k],
            options[k],
            bool(link["extra"]),
        )
    if versions() != plan["code"]:
        raise ValueError("Changed before issuance")
    locked = ids.write(
        out / "decisions.json", {"plan": plan[ids.DIGEST], "rows": decisions}
    )
    index, _, events, _ = forecast.schedules(method)
    context = {"choice": locked[ids.DIGEST], "split": "val", "index": index[ids.DIGEST]}
    send = {}
    for k, args in tasks.items():
        params = decisions[k]["params"]
        schedules = events[method["tasks"][links[k]["case"]]["binding"]["public"]]
        send[k] = (
            *args,
            {n: support[k][n] for n in params},
            context,
            (schedules, params),
        )
    issued = execute(attempt, send, workers)
    receipt = ids.write(
        out / "issued.json",
        context | {"records": {k: content_hash(v) for k, v in issued.items()}},
    )
    return decisions, issued, receipt


def run(
    root: Path,
    prev: Path,
    parent: Path,
    decision: str,
    pairs: str,
    study: str,
    issued: str,
    original: str,
    workers: int,
) -> str:
    out = root / "extended"
    with _lock(out):
        ref, data = decide.verify(root / "synthesis", prev, decision)
        offers, context = preparation(root, ref, data[4], pairs, study)
        plan = ids.write(
            out / "plan.json",
            {
                "decision": decision,
                "pairs": pairs,
                "study": study,
                "code": versions(),
                "context": context,
                **offers,
            },
        )
        d, forecasts, record = solve(root, out, parent, ref, data, plan, workers)
        reference, method, links, sources, pins = score.load(
            root / "synthesis", prev, issued, original
        )
        if (reference, method, links, record["index"]) != (
            ref,
            data[1],
            data[2],
            pins[-1],
        ):
            raise ValueError("Validation mismatch")
        _, base, held = sources["val"]
        panels = {}
        for k, link in links.items():
            case = link["case"]
            models = {n: base[k][n] for n in signatures.OPERATORS} | forecasts[k]
            metrics = {
                n: evaluate.forecasts(method["tasks"][case], v["fitted"], held[case])
                for n, v in models.items()
            }
            for name in d[k]["train"].keys() - metrics.keys():
                metrics[name] = {"nmse": None, "warnings": ["no training parameters"]}
            panels[k] = d[k] | {"val": metrics}
        if versions() != plan["code"]:
            raise ValueError("Pipeline changed during evaluation")
        return ids.write(
            out / "scores.json",
            {
                "issued": record[ids.DIGEST],
                "previous": [issued, original],
                "summary": shortlist.summarize(panels),
                "rows": panels,
            },
        )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prev", "parent"):
        p.add_argument(name, type=Path)
    for name in ("decision", "pairs", "study", "issued", "original"):
        p.add_argument(name)
    p.add_argument("--workers", type=int, default=1)
    print(run(**vars(p.parse_args())))
