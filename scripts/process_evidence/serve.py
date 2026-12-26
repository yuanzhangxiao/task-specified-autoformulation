"""Freeze all training choices before issuing opening measurements and schedules."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import issue
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.joint_construction import deploy, training
from scripts.route_replay import api

from . import coordinates, selection, study


def runtime(src: training.Sources):
    return ids.content_hash(
        [
            deploy.runtime(src),
            ids.sha(Path(__file__)),
            study.fingerprint((selection, coordinates, issue)),
        ]
    )


def decisions(src: training.Sources, pin: str):
    """Require a full set of sealed training decisions and all their provenance."""
    directory = src.root / "selected"
    book = ids.read(directory / "manifest.json", pin)
    plan = ids.read(directory / "plan.json", book["plan"])
    expected = selection.protocol(plan["public"], plan["training"])
    if ids.content_hash(expected) != book["plan"]:
        raise ValueError("Changed model selection procedure")
    index, briefs, parents = src.original.load()
    roster = training.full_entries(index["tasks"], briefs)
    if sorted(book["tasks"]) != roster:
        raise ValueError("Missing system")
    fitting = ids.read(src.root / "training/manifest.json", plan["training"])
    if sorted(fitting["tasks"]) != roster or fitting["protocol"] != plan["method"]:
        raise ValueError("Different training roster or method")
    out = {}
    for key in roster:
        b = briefs[key.split("/")[0]]
        item = ids.read(directory / key / "selection.json", book["tasks"][key])
        if (
            item["key"] != key
            or item["plan"] != book["plan"]
            or item["parent"] != parents[key]["parent"]
            or item["training"] != fitting["tasks"][key]["input"]
            or item["public"] != b.task.model_dump(mode="json")
            or item["packet"] != index["tasks"][key]["intake"]
            or any(
                g + "/primary" not in item["choices"]
                for g in (*selection.POOL, "legacy")
            )
        ):
            raise ValueError("Mismatched model or assignment")
        out[key] = (b, item)
    return out


def registration(src: training.Sources, pin: str, models):
    packets = read_json(src.original.pilot / "intake.json")["packets"]
    tasks = {}
    for k, (_, item) in models.items():
        packet = item["packet"]
        tasks[k] = {
            **packets[packet],
            "packet": packet,
            "selection": item[ids.DIGEST],
            "scales": item["settings"]["sd"],
            "choices": sorted(item["choices"]),
        }
    return {
        "selection": pin,
        "tasks": tasks,
        "phase": deploy.SEMANTICS,
        "events": deploy.EVENTS,
        "runtime": runtime(src),
        "evaluator": ids.sha(Path(deploy.__file__).with_name("validation_packet.py")),
        "primary": selection.PRIMARY,
        "fallback": ["common_parent", "persistence"],
    }


def freeze(src: training.Sources, pin: str):
    return ids.write(
        src.root / "lock.json", registration(src, pin, decisions(src, pin))
    )[ids.DIGEST]


def answer(brief, item: dict, q: dict, parent: dict):
    """Reuse the existing forecast and fallback logic for differential equations."""
    ordinary = {}
    links = {}
    for name, c in item["choices"].items():
        k = c["key"]
        if (
            k not in ("parent", "numerical_only")
            and "readout" in item["records"][k]["option"]
        ):
            links[name] = c
        else:
            ordinary[name] = c
    if not links:
        return deploy.answer(brief, item, q, parent)
    if "backup" in item["choices"]:
        raise ValueError("Reserved comparison name")
    ordinary["backup"] = {"key": "parent", "supported": False}
    reply = deploy.answer(brief, item | {"choices": ordinary}, q, parent)
    predictions = reply["forecasts"]
    backup = predictions.pop("backup")
    cache = {}
    for name, c in sorted(links.items()):
        key = c["key"]
        if key not in cache:
            cache[key] = coordinates.simulate(
                brief, item["settings"], item["records"][key], q
            )
        y, details = cache[key]
        issues = details["issues"]
        if bool(issues) != (y is None):
            raise ValueError("Inconsistent qualification")
        if y is None:
            y = backup["curve"]["targets"]
        if deploy.check(brief, q, y):
            raise ValueError("Failed output admission")
        predictions[name] = {
            "selected": key,
            "served": backup["served"] if issues else key,
            "issues": issues,
            "supported": bool(c["supported"] and not issues),
            "curve": {"time": q["time"], "targets": y, "fallback": bool(issues)},
        }
    return reply


def predict(src: training.Sources, lock: str, requests: str, reverse=False):
    """Check the entire blinded request roster before predicting the first event."""
    root = src.root
    book = ids.read(root / "lock.json", lock)
    models = decisions(src, book["selection"])
    if lock != ids.content_hash(registration(src, book["selection"], models)):
        raise ValueError("Different frozen runtime or decisions")
    tickets = ids.read(root / "requests/manifest.json", requests)
    if tickets["lock"] != lock or tickets["tasks"].keys() != models.keys():
        raise ValueError("Mismatched requests")
    batch = {}
    for k, (b, item) in models.items():
        q = ids.read(root / "requests" / k / "questions.json", tickets["tasks"][k])
        ids.exact(q, {ids.DIGEST, "key", "lock", "request"})
        if q["key"] != k or q["lock"] != lock:
            raise ValueError("Unrelated questions")
        deploy.check_questions(b, item["packet"], q["request"])
        batch[k] = q
    out = root / "predictions"
    results = {}
    with _lock(out):
        for k in sorted(models, reverse=reverse):
            b, item = models[k]
            answers = {}
            for row in sorted(
                batch[k]["request"]["batch"], key=lambda r: r["slot"], reverse=reverse
            ):
                q = row["schedule"]
                (parent,) = api.predict_public(
                    src.original.replay / "parents" / k, item["parent"], [q]
                )
                answers[row["slot"]] = answer(b, item, q, parent)
            payload = locks.plain(
                {
                    "key": k,
                    "lock": lock,
                    "request": batch[k][ids.DIGEST],
                    "responses": answers,
                }
            )
            results[k] = ids.write(out / k / "curves.json", payload)[ids.DIGEST]
            print("Served", k[:7], len(answers), flush=True)
        if runtime(src) != book["runtime"]:
            raise ValueError("Changed runtime")
        tag = ids.write(
            out / "manifest.json", {"lock": lock, "request": requests, "tasks": results}
        )[ids.DIGEST]
        if reverse:
            ids.write(out / "replay.json", {"lock": lock, "predictions": tag})
        return tag


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "predict"))
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--requests")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    src = training.Sources.at(a.base, a.root)
    if a.mode == "freeze" and not (a.requests or a.reverse):
        print(freeze(src, a.pin))
    elif a.mode == "predict" and a.requests:
        print(predict(src, a.pin, a.requests, a.reverse))
    else:
        p.error("Specify a selection for freeze or both lock and requests for predict")


if __name__ == "__main__":
    cli()
