"""Training-only graph diagnosis and a matched, one-coefficient revision."""

from __future__ import annotations

import argparse
from functools import partial
from itertools import combinations
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_diagnosis import order
from scripts.graph_release import locks, release
from scripts.orion_feedback import data
from scripts.orion_grouped import cold

from . import (
    edits,
    evaluate,
    feedback,
    optimize,
    predict,
    prefix,
    ranking,
    search,
    train,
)


def identity():
    return {
        "solver": prefix.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                *[
                    Path(m.__file__)
                    for m in (feedback, feedback.partition, order, evaluate)
                ],
            )
        },
    }


def observe(rows: list[dict]) -> dict:
    """Measure order and retain every robust reversal of a distinct measured start."""
    u, y, scales, _ = data.prepare(rows)
    events = [data.event(row, u, y, training=True) for row in rows]
    clock = events[0].t
    if any(not np.array_equal(e.t, clock) for e in events):
        raise ValueError("Order check needs an aligned grid")
    scale = scales["output"]
    identifiers = [e["trajectory_id"] for e in rows]
    check = order.audit(
        clock, [e.u for e in events], [e.y for e in events], common_hidden=True
    )
    tol = scale * feedback.TOL
    conflicts = []
    for name in ("equal_start", "crossing"):
        sample = check[name]
        if sample:
            sample["events"] = [identifiers[i] for i in sample["indices"]]
    for i, j in combinations(range(len(rows)), 2):
        if events[i].y[0] == events[j].y[0]:
            continue
        if events[i].y[0] > events[j].y[0]:
            i, j = j, i
        a, b = events[i], events[j]
        shared = np.logical_and.accumulate(a.u == b.u)
        for k in np.flatnonzero(shared & (a.y - b.y > 2 * tol)):
            conflicts.append(
                {
                    "low": identifiers[i],
                    "high": identifiers[j],
                    "sample": int(k),
                    "time": float(clock[k]),
                    "gap": float(a.y[k] - b.y[k]),
                }
            )
    status = "order_unresolved"
    if check["equal_start"] and check["equal_start"]["minimum_max_abs"] > tol:
        status = "identical_start_conflict"
    elif conflicts:
        status = "return_path_required_for_tolerance"
    return {"status": status, "tolerance": tol, "order": check, "reversals": conflicts}


def omissions(text: str, rows: list[dict]) -> dict:
    """Retrospective audit only. Never use these results to decide on the graph."""
    groups = {}
    for mode in ("singles", "omissions"):
        try:
            members = train.configuration(text, rows, mode)["assign"]
        except ValueError as exc:
            groups[mode] = {"unavailable": str(exc)}
            continue
        groups[mode] = {}
        for k, ids in members.items():
            try:
                status = observe(train.subset(rows, ids))["status"]
            except ValueError:
                status = "insufficient_input_or_output_variation"
            groups[mode][k] = {"removed": ids, "status": status}
    return groups


def validation(model: dict, rows: list[dict], witness: dict) -> dict:
    """Audit the complete fit and measure the predicted sign on each reversal."""
    graph = model["baseline"]
    sigma = graph["scales"]["output"]
    curves = {e["trajectory_id"]: feedback.forecast(model, inputs(e)) for e in rows}
    scores = {
        e["trajectory_id"]: evaluate.one(
            curves[e["trajectory_id"]], np.asarray(e["targets"][graph["target"]]), sigma
        )
        for e in rows
    }
    if any("failure" in w or w["review"] for w in scores.values()):
        return {"failure": "Independent integration", "scores": scores}
    response = []
    for v in witness["reversals"]:
        x, z = curves[v["low"]], curves[v["high"]]
        k = v["sample"]
        predicted_gap = x["predicted"][k] - z["predicted"][k]
        response.append(
            {
                "predicted_gap": predicted_gap,
                "direction": predicted_gap > 0,
                "above_resolution": predicted_gap > 2 * witness["tolerance"],
            }
        )
    return {
        "mean": fmean(v["nmse"] for v in scores.values()),
        "scores": scores,
        "response": response,
        "curves": curves,
    }


def extra(panel, terms, p, locked, receive):
    trial = feedback.solve(panel, terms, p, receive, locked)
    if trial["point"] is None:
        return trial | {"audit": {"failure": "No finite evaluation"}}
    try:
        review = feedback.check(panel, terms, receive, np.asarray(trial["point"]))
    except (ValueError, ArithmeticError) as err:
        review = {"failure": str(err)}
    return trial | {"audit": review}


def best(records: dict, indices: list[str]) -> str:
    """Minimize full-training error, keeping the incumbent on numerical ties."""
    chosen = None
    for k in indices:
        value = records[k]["result"].get("mean")
        if value is not None and (
            chosen is None or value < records[chosen]["result"]["mean"] - 1e-12
        ):
            chosen = k
    if chosen is None:
        raise ValueError("No qualified full fit")
    return chosen


def choose(records: dict, incumbent: str, witness: dict, menus: dict) -> dict:
    fixed = best(records, [incumbent, *menus["old"]])
    returned = best(records, [incumbent, *menus["feedback"]])
    triggered = witness["status"] == "return_path_required_for_tolerance"
    return {
        "complete": incumbent,
        "old": fixed,
        "feedback": returned,
        "triggered": returned if triggered else incumbent,
        "refit": "refit",
    }


def setup(public: Path, full: Path):
    text, rows = release.packet(public)
    base, plan, models = train.locked(full, text, rows)
    if plan["assign"] != {"full": []} or not feedback.candidates():
        raise ValueError("Need a complete one-way parent")
    contract, _ = cold.scope(text, rows)
    if "excluded" in contract:
        raise ValueError("Incompatible contract")
    cfg = {
        "training": base["artifact_sha256"],
        "public": content_hash([text, rows]),
        "budget": optimize.CAP,
        "tolerance": feedback.TOL,
    }
    return text, rows, models["full"], cfg


def run(root: Path, public: Path, full: Path):
    cold.separate(root, [public, full])
    text, rows, graphs, config = setup(public, full)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, config, code)
        obs = observe(rows)
        records = {}

        def register(label, model):
            key = content_hash([pin, label, model, obs])
            evidence = locks.stage(
                root, label + "-rollout", key, partial(validation, model, rows, obs)
            )
            records[label] = {"model": model, "result": evidence}

        for k in ("parent", *search.ARMS):
            register(k, {"baseline": graphs[k], "feedback": None})
        first = best(records, list(records))
        graph = graphs[first]
        terms, p = predict.unpack(graph)
        base = sealed_read(full / "full" / "parent.json")["parent"]["model"]
        samples, locked, _ = optimize.basis(rows, base)
        panel = optimize.Panel(samples)
        hidden = feedback.candidates()
        pool = tuple(k for k in edits.MENU if k not in terms)
        rank = locks.stage(
            root,
            "ranking",
            content_hash([pin, first, graph]),
            partial(
                ranking.propose,
                panel.grid,
                panel.y,
                p,
                terms,
                optimize.live(p, locked),
                pool,
                len(hidden),
            ),
        )
        menus = {"old": [], "feedback": []}
        for arm, options in (("old", rank["chosen"]), ("feedback", hidden)):
            for i, option in enumerate(options):
                label = f"{arm}-{i}"
                menus[arm].append(label)
                receive = option if arm == "feedback" else None
                job = (
                    partial(extra, panel, terms, p, locked, option)
                    if receive
                    else partial(panel.fit, (*terms, option), np.r_[p, 0.0], locked)
                )
                key = content_hash([pin, graph, arm, option])
                trial = locks.stage(root, label, key, job)
                if "failure" in trial["audit"]:
                    records[label] = {"result": {"failure": trial["audit"]["failure"]}}
                else:
                    register(label, feedback.export(graph, trial, receive))
                records[label].update(trial=trial, addition=option)
                print(
                    label,
                    option,
                    trial["calls"],
                    records[label]["result"].get("mean"),
                    records[label]["result"].get("failure"),
                    flush=True,
                )
        selected = choose(records, first, obs, menus)
        if identity() != code:
            raise ValueError("Changed solver")
        return sealed_write(
            root / "decision.json",
            {
                "plan": pin,
                "training_only": True,
                "observation": obs,
                "choices": selected,
                "trials": records,
                "menus": menus,
                "deletions": omissions(text, rows),
            },
        )


def locked_decision(root: Path, public: Path, full: Path):
    _, rows, _, cfg = setup(public, full)
    pin = cold.check_plan(root, cfg, identity())
    result = sealed_read(root / "decision.json")
    if result["plan"] != pin or result["observation"] != observe(rows):
        raise ValueError("Wrong input or experiment")
    return rows, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ["root", "public", "full"]:
        parser.add_argument("--" + label, type=Path, required=True)
    result = run(**vars(parser.parse_args()))
    print(result["artifact_sha256"], result["choices"])


if __name__ == "__main__":
    main()
