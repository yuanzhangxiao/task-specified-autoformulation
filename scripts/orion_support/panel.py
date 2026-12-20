"""Issue once after joint fitting, score after issue, recheck all four arms."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research import integrated_forecast
from autoformalism.staged_topology import content_hash
from scripts.graph_family import evaluate, flow, optimize, predict, search
from scripts.graph_release import release
from scripts.orion_feedback import data
from scripts.orion_grouped import panel as ledger

from . import joint

ARMS = ("parent", "broad", *joint.ARMS)


def identity() -> str:
    """Bind the forecast, evaluation and record implementations."""
    sources = [evaluate, integrated_forecast, data, ledger]
    return content_hash(
        [
            joint.identity(),
            predict.identity(),
            Path(__file__).read_text(),
            *[Path(m.__file__).read_text() for m in sources],
        ]
    )


def replay(parent, panel, trial, request):
    """Recheck fine-grid qualification before independent adaptive integration."""
    terms, point = trial["terms"], trial["point"]
    if point is None:
        return {"failure": trial["audit"]["failure"]}
    try:
        audit = panel.audit(tuple(terms), np.asarray(point))
    except (ValueError, ArithmeticError) as err:
        audit = {"failure": str(err)}
    if audit != trial["audit"]:
        raise ValueError("Could not reproduce saved qualification")
    if "failure" in audit:
        failed = {"failure": audit["failure"]}
        if "grid_difference" in audit:
            failed["illustration_only"] = predict.forecast(
                search.export(parent, point, terms), request
            )
        return failed
    return predict.forecast(search.export(parent, point, terms), request)


def objective(panel, trial):
    """Evaluate historical and new points on the exact optimizer grid."""
    if trial["point"] is None:
        return None
    z = flow.Flow(panel.grid, tuple(trial["terms"])).evaluate(np.array(trial["point"]))
    e = panel.grid.w * (z[:, 0] - panel.y)
    loss = float(e @ e)
    if trial.get("loss", loss) != loss:
        raise ValueError("Incorrect recorded solver objective")
    return loss


def issue(assign, jobs, history, trials, requests):
    """No omitted responses or other models as substitutes for a failed solve."""
    records = {}
    for tag, item in assign.items():
        key = item["omitted"]
        rows, parent, _ = jobs[tag]
        ids = [r["trajectory_id"] for r in rows]
        if (
            key in records
            or set(ids) != set(requests) - {key}
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("Assignment mismatch")
        req = requests[key]
        events, locked, p = optimize.basis(rows, parent)
        panel = optimize.Panel(events)
        if history[tag]["terms"] != trials[tag]["clean"]["terms"] or (
            locked and history[tag]["point"][1] != p[1]
        ):
            raise ValueError("Historical control uses a different problem")
        fitted = {
            "parent": {"point": p.tolist(), "terms": [], "audit": panel.audit((), p)},
            "broad": history[tag],
            **trials[tag],
        }
        records[key] = {
            "tag": tag,
            "request": content_hash(req),
            "output_sd": parent["scales"]["output"],
            "arms": {
                arm: {
                    "curve": replay(parent, panel, fitted[arm], req),
                    "objective": objective(panel, fitted[arm]),
                    "terms": fitted[arm]["terms"],
                    "training": fitted[arm]["audit"].get("training_nmse"),
                    "training_gap": fitted[arm]["audit"].get("grid_difference"),
                    "calls": fitted[arm].get("calls"),
                    "stop": fitted[arm].get("solver"),
                }
                for arm in ARMS
            },
        }
        if (
            fitted["clean"]["terms"] == fitted["hindsight"]["terms"]
            and records[key]["arms"]["clean"] != records[key]["arms"]["hindsight"]
        ):
            raise ValueError("Identical fits changed on replay")
    if set(records) != set(requests):
        raise ValueError("Missing assignments")
    return records


def metrics(curve, time, y, sd, common):
    """Error after the prescribed initial value, with first post-start maximum."""
    basic = evaluate.one(curve, y, sd)
    if "failure" in basic:
        if "illustration_only" in curve:
            basic["illustration_only"] = metrics(
                curve["illustration_only"], time, y, sd, common
            )
        return basic
    p = np.asarray(curve["predicted"])
    pred = int(np.argmax(p[1:])) + 1
    ref = int(np.argmax(y[1:])) + 1
    return {
        **basic,
        "common": float(np.mean(((p[1:] - y[1:]) / common) ** 2)),
        "bias": float(np.mean(p[1:] - y[1:])),
        "peak_at": float(time[pred]),
        "observed_peak_at": float(time[ref]),
        "delay": float(time[pred] - time[ref]),
    }


def qualified(item):
    return "failure" not in item and not item["review"]


def summarize(cases):
    """Require all cases for panel summaries, separating the paired intersection."""
    if not cases or any(set(c) != set(ARMS) for c in cases.values()):
        raise ValueError("Incomplete comparisons")
    results = {}
    for arm in ARMS:
        block = [record[arm] for record in cases.values()]
        eligible = [v for v in block if qualified(v)]
        losses = [r["nmse"] for r in eligible]
        complete = len(losses) == len(block)
        results[arm] = {
            "eligible": len(eligible),
            "failed": sum("failure" in v for v in block),
            "review": sum(v.get("review", False) for v in block),
            "largest_gap": max((v["gap"] for v in block if "gap" in v), default=None),
            "mean": float(np.mean(losses)) if complete else None,
            "median": float(np.median(losses)) if complete else None,
            "worst": max(losses) if complete else None,
            "common": float(np.mean([v["common"] for v in block]))
            if complete
            else None,
            "training": float(np.mean([v["training"] for v in block]))
            if complete
            else None,
        }
    return results


def paired(cases):
    """No arm may borrow coverage or predictions from the other arm."""
    matched = {
        k: v for k, v in cases.items() if all(qualified(v[arm]) for arm in joint.ARMS)
    }
    return {
        "events": sorted(matched),
        "means": {
            arm: float(np.mean([v[arm]["nmse"] for v in matched.values()]))
            if matched
            else None
            for arm in joint.ARMS
        },
        "lower": {
            arm: sum(v[arm]["nmse"] < v[other]["nmse"] for v in matched.values())
            for arm, other in (joint.ARMS, joint.ARMS[::-1])
        },
        "same_support": [
            k
            for k, v in matched.items()
            if v["clean"]["terms"] == v["hindsight"]["terms"]
        ],
    }


def score(saved, rows):
    """Only the public training events already matched to the frozen requests."""
    source, target, scales, _ = data.prepare(rows)
    common = scales["output"]
    truth = {r["trajectory_id"]: r for r in rows}
    records = saved["records"]
    if set(truth) != set(records) or len(truth) != len(rows):
        raise ValueError("Unpaired observations")
    cases = {}
    for key, info in records.items():
        if content_hash(integrated_forecast.inputs(truth[key])) != info["request"]:
            raise ValueError("Input schedule or start changed")
        e = data.event(truth[key], source, target, training=True)
        cases[key] = {
            arm: {
                **{k: v for k, v in trial.items() if k != "curve"},
                **metrics(trial["curve"], e.t, e.y, info["output_sd"], common),
            }
            for arm, trial in info["arms"].items()
        }
    return {
        "issued": saved["artifact_sha256"],
        "truth": content_hash(rows),
        "common_output_sd": common,
        "cases": cases,
        "summary": summarize(cases),
        "paired": paired(cases),
    }


def run(a):
    with _lock(a.root):
        stamp = identity()
        decisions, assign, jobs, history, trials = joint.read(a)
        rows = release.packet(a.public)[1]
        requests = {r["trajectory_id"]: integrated_forecast.inputs(r) for r in rows}
        records = issue(assign, jobs, history, trials, requests)
        if stamp != identity():
            raise ValueError("Changed forecast code")
        saved = ledger._record(
            a.root / "forecasts.json",
            {"source": stamp, "decisions": decisions, "records": records},
            a.stage == "issue",
        )
        print("issued", saved["artifact_sha256"], flush=True)
        if a.stage != "issue":
            result = ledger._record(
                a.root / "scores.json", score(saved, rows), a.stage == "score"
            )
            print(
                "scores", result["artifact_sha256"], result["summary"], result["paired"]
            )


if __name__ == "__main__":
    parser = joint.parser()
    parser.add_argument("stage", choices=("issue", "score", "verify"))
    run(parser.parse_args())
