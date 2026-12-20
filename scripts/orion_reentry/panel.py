"""Freeze the entire paired forecast ledger before opening the scoring stage."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean, median

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_findings import replay
from scripts.graph_release import locks, release
from scripts.orion_feedback.data import prepare
from scripts.orion_grouped import cold
from scripts.orion_grouped.panel import _record, _stage

from . import clock, model, review, train


def verified(a):
    jobs = train.roster(a)
    pin = cold.check_plan(a.root, train.config(jobs), train.identity())
    saved = sealed_read(a.root / "decisions.json")
    if saved["plan"] != pin or saved["records"].keys() != jobs.keys():
        raise ValueError("Changed assignment or fit plan")
    decisions = {}
    for tag, (text, rows, prior, _, _) in jobs.items():
        decision = model.verify(
            text, rows, checkpoint=a.root / "fits" / tag, prior=prior
        )
        if decision["artifact_sha256"] != saved["records"][tag]:
            raise ValueError("Changed fit")
        decisions[tag] = decision
    return saved["artifact_sha256"], jobs, decisions


def _issue(decision, q):
    results = {}
    for arm in review.ARMS[:3]:
        try:
            results[arm] = {
                "predicted": model.predict(model.selected(decision, arm), q)
            }
        except (ValueError, ArithmeticError) as exc:
            results[arm] = {"failure": str(exc)}
    return {"request": content_hash(q), "values": results}


def requests(a, jobs):
    """Only pass the same initial values and schedules to the two models."""
    given = {r["trajectory_id"]: inputs(r) for r in release.packet(a.public)[1]}
    probe = release.read_json(a.synthetic.parent / "requests.json")
    seen = {"event": [], "group": []}
    roster = {}
    for tag, (_, _, _, _, omitted) in jobs.items():
        if tag == "synthetic":
            roster[tag] = {str(i): q for i, q in enumerate(probe)}
        elif omitted:
            mode = tag.split("/")[0]
            seen[mode].extend(omitted)
            roster[tag] = {name: given[name] for name in omitted}
    if any(sorted(ids) != sorted(given) for ids in seen.values()):
        raise ValueError("Omissions must cover the packet exactly once in each design")
    return roster


def freeze(a, pin, decisions, roster, create):
    """Bind all predictions including failures. Do not fit or inspect any responses."""
    folder = a.root / "issued"
    config = {"decisions": pin, "inputs": content_hash(roster)}
    code = {
        "upstream": train.identity(),
        "panel": content_hash(Path(__file__).read_text()),
        "replay": content_hash(Path(replay.__file__).read_text()),
    }
    stamp = (locks.pin if create else cold.check_plan)(folder, config, code)
    records = {}
    for tag, events in roster.items():
        row = records[tag] = {}
        for name, q in events.items():
            key = content_hash([stamp, tag, name, q])
            item = _stage(
                folder / tag,
                content_hash(name),
                key,
                lambda d=decisions[tag], r=q: _issue(d, r),
                create,
            )
            if item["request"] != content_hash(q) or set(item["values"]) != set(
                review.ARMS[:3]
            ):
                raise ValueError("Incorrect request or missing control")
            row[name] = item
    return _record(
        a.root / "forecasts.json", {"plan": stamp, "records": records}, create
    )


def metrics(t, y, pred, sd):
    """Post-initial normalized error and earliest global extremum timing errors."""
    y, pred, t = map(np.asarray, (y, pred, t))
    if (
        not np.isfinite([t, y, pred]).all()
        or y[0] != pred[0]
        or len(y) < 2
        or not sd > 0
        or not np.all(np.diff(t) > 0)
    ):
        raise ValueError("Wrong time grid, values or measured start")
    delta = [
        abs(float(t[f(y[1:]) + 1] - t[f(pred[1:]) + 1])) for f in (np.argmax, np.argmin)
    ]
    return {
        "nmse": float(np.mean(((y[1:] - pred[1:]) / sd) ** 2)),
        "timing": sum(delta) / (2 * float(t[-1] - t[0])),
    }


def reference(export, q):
    """Replay with independent step selection on each linear input segment."""
    e, p = model.coordinates(export, q)
    family = export["family"]
    start = [0.0, p[10], p[11], e.y[0]]
    z = replay.piecewise(
        e.t, e.u, start, lambda state, v: clock.field(state, v[0], p, family)
    )
    s = export["scales"]
    return s["output_origin"] + export["orientation"][1] * s["output"] * z[:, -1]


def earlier(a, roster):
    """Open earlier submissions only after the lock and check request alignment."""
    old = {}
    for mode, directory in (("event", a.nested), ("group", a.grouped)):
        sealed = sealed_read(directory / "panel/predictions.json")
        if (
            sealed["decisions"]
            != sealed_read(directory / "panel/decisions.json")["artifact_sha256"]
        ):
            raise ValueError("Changed earlier forecast parent")
        old[mode] = sealed["records"]
    root = a.synthetic.parent / "evaluation"
    prior = sealed_read(root / "plan.json")
    score = sealed_read(root / "scores.json")
    cases = list(roster["synthetic"].values())
    if score["plan"] != prior["artifact_sha256"] or sealed_read(
        a.synthetic.parent / "manifest.json"
    )["requests"] != content_hash(cases):
        raise ValueError("Wrong synthetic plan or requests")
    truth = []
    for i, q in enumerate(cases):
        reply = sealed_read(root / f"answer-{i}.json")
        if reply["plan"] != content_hash([score["plan"], i, q]):
            raise ValueError("Unverified synthetic reference")
        truth.append(reply["value"])
    if content_hash(truth) != score["answers"]:
        raise ValueError("Wrong answers")
    return old, prior["config"]["submissions"]["intervals"]["records"], truth


def stats(items):
    out = {}
    for arm in review.ARMS:
        valid = [x[arm] for x in items if "nmse" in x[arm]]
        nmse = [x["nmse"] for x in valid]
        out[arm] = {
            "covered": len(valid),
            "expected": len(items),
            "mean": fmean(nmse) if len(valid) == len(items) and valid else None,
            "median_scored": median(nmse) if valid else None,
            "worst_scored": max(nmse, default=None),
            "timing_scored": fmean(x["timing"] for x in valid) if valid else None,
        }
    return out


def score(a, decisions, jobs, roster, frozen):
    old, probe, truth = earlier(a, roster)
    rows = {r["trajectory_id"]: r for r in release.packet(a.public)[1]}
    groups = {}
    for tag, requests_ in roster.items():
        mode, _, part = tag.partition("/")
        decision = decisions[tag]
        pack = groups.setdefault(mode, {"parts": {}, "events": {}})
        _, target, scales, _ = prepare(jobs[tag][1])
        sd = scales["output"]
        events = {}
        for name, q in requests_.items():
            item = frozen["records"][tag][name]
            if item != _issue(decision, q):
                raise ValueError("Replay differs from frozen curves")
            if mode == "synthetic":
                y = truth[int(name)]["reference"]
                parent = probe[int(name)]["curve"]
            else:
                y = rows[name]["targets"][target]
                if mode == "event":
                    prev = old[mode][a.public.name][name]["arms"]["nested"]
                else:
                    prev = old[mode][a.public.name + "/" + part][name]["values"][
                        decision["family"]
                    ]
                parent = prev["predicted"][target]
            scores = {}
            for arm, value in item["values"].items():
                if "failure" in value:
                    scores[arm] = value
                    continue
                pred = value["predicted"][target]
                if arm == "original" and not np.allclose(
                    parent, pred, rtol=0, atol=1e-9 * sd
                ):
                    raise ValueError("Earlier original forecasts disagree")
                z = reference(model.selected(decision, arm), q)
                scores[arm] = metrics(q["time"], y, pred, sd) | {
                    "solver_gap_sd": float(np.max(abs(z - pred)) / sd)
                }
                if arm == "original":
                    scores[arm]["original_gap_sd"] = float(
                        np.max(np.abs(np.subtract(parent, pred))) / sd
                    )
            for policy in ("unchanged", "automatic"):
                scores[policy] = (
                    scores[decision["slots"][policy]]
                    if "slots" in decision
                    else {"failure": "abstained"}
                )
            events[name] = scores
        pack["events"].update(events)
        pack["parts"][part or mode] = stats(list(events.values()))
    for pack in groups.values():
        pack["summary"] = stats(list(pack["events"].values()))
    return sealed_write(
        a.root / "scores.json",
        {"forecasts": frozen["artifact_sha256"], "groups": groups},
    )


def run(a):
    with _lock(a.root):
        pin, jobs, decisions = verified(a)
        roster = requests(a, jobs)
        frozen = freeze(a, pin, decisions, roster, a.stage == "freeze")
        if a.stage == "freeze":
            return frozen
        return score(a, decisions, jobs, roster, frozen)


if __name__ == "__main__":
    cli = train.parser()
    cli.add_argument("--stage", choices=("freeze", "score"), required=True)
    args = cli.parse_args()
    print(args.stage, run(args)["artifact_sha256"])
