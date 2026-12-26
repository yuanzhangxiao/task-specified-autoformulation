"""Freeze a roster of training-only decisions, then issue blinded open-loop curves."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.efficient_assessment import pilot_check
from scripts.feedback_paths import issue
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.route_replay import api

from . import panel, training
from .training import Sources

EVENTS = 4
SEMANTICS = "development-validation-only-1"


def runtime(src: Sources) -> str:
    paths = [
        Path(__file__),
        Path(__file__).with_name("validation_packet.py"),
        Path(pilot_check.__file__),
        Path(issue.__file__),
        Path(api.__file__),
    ]
    return ids.content_hash([src.protocol(), {p.name: ids.sha(p) for p in paths}])


def decisions(src: Sources, pin: str):
    """Whole-panel check. No schedule can arrive until all decisions are fixed."""
    folder = src.root / "selected"
    book = ids.read(folder / "manifest.json", pin)
    config = ids.read(folder / "plan.json", book["plan"])
    if book["plan"] != ids.content_hash(
        panel.protocol(config["recovery"], config["verification"])
    ):
        raise ValueError("Different policy")
    index, briefs, parents = src.original.load()
    expected = training.full_entries(index["tasks"], briefs)
    if sorted(book["tasks"]) != expected:
        raise ValueError("Not all decisions are locked")
    out = {}
    for k, ticket in book["tasks"].items():
        item = ids.read(folder / k / "selection.json", ticket)
        brief = briefs[k.split("/")[0]]
        if (
            item["key"] != k
            or item["plan"] != book["plan"]
            or item["parent"] != parents[k]["parent"]
            or item["public"] != brief.task.model_dump(mode="json")
            or item["packet"] != index["tasks"][k]["intake"]
            or config["primary"] not in item["choices"]
        ):
            raise ValueError("Unexpected model, task or parent")
        out[k] = (brief, item)
    return out


def freeze(src: Sources, selected: str) -> str:
    packets = read_json(src.original.pilot / "intake.json")["packets"]
    tasks = {}
    for k, (_, item) in decisions(src, selected).items():
        packet = item["packet"]
        tasks[k] = {
            "packet": packet,
            "selection": item[ids.DIGEST],
            "scales": item["settings"]["sd"],
            "choices": sorted(item["choices"]),
            **packets[packet],
        }
    return ids.write(
        src.root / "lock.json",
        {
            "selection": selected,
            "tasks": tasks,
            "phase": SEMANTICS,
            "events": EVENTS,
            "runtime": runtime(src),
            "evaluator": ids.sha(Path(__file__).with_name("validation_packet.py")),
            "primary": panel.MAIN + "/primary",
            "fallback": ["common_parent", "persistence"],
        },
    )[ids.DIGEST]


def check_questions(brief, packet: str, request: dict):
    ids.exact(request, {"packet", "batch"})
    batch = request["batch"]
    if (
        request["packet"] != packet
        or not isinstance(batch, list)
        or len(batch) != EVENTS
    ):
        raise ValueError("Different request or coverage")
    seen = set()
    for row in batch:
        ids.exact(row, {"slot", "schedule"})
        slot = row["slot"]
        if not isinstance(slot, str) or not slot.strip() or slot in seen:
            raise ValueError("Duplicate or empty slot")
        seen.add(slot)
        q = row["schedule"]
        issue.schedule_only(brief, [q])
        series = [
            q["time"],
            *q["inputs"].values(),
            *q["auxiliaries"].values(),
            list(q["initial"].values()),
            list(q["covariates"].values()),
        ]
        if any(
            type(v) not in (int, float) or not math.isfinite(v)
            for seq in series
            for v in seq
        ):
            raise ValueError("Invalid schedule values")
        constant(q, brief)


def constant(q, brief):
    out = {name: [v] * len(q["time"]) for name, v in q["initial"].items()}
    if check(brief, q, out):
        raise ValueError("Invalid initial measurement")
    return out


def check(brief, q, curve):
    return pilot_check.check_curve(
        q["initial"], len(q["time"]), brief.task.domains, curve
    )["issues"]


def answer(brief, item: dict, q: dict, parent: dict) -> dict:
    """Simulate each equation once per event. A fallback receives no endorsement."""
    if parent["design"] != ids.content_hash(q):
        raise ValueError("Different parent request")
    backup = parent["predicted"]
    served = "parent"
    if parent["fallback"] or check(brief, q, backup):
        served, backup = "persistence", constant(q, brief)
    delivered = {}
    forecasts = {}
    for policy, choice in sorted(item["choices"].items()):
        k = choice["key"]
        if k not in delivered:
            if k == "parent" or k == "numerical_only":
                curve, route, observed = backup, served, []
            else:
                rec = item["records"][k]
                curve, details = issue.simulate(brief, item["settings"], rec, q)
                observed = details["issues"]
                route = k
                if curve is None:
                    if not observed:
                        raise ValueError("Silent numerical failure")
                    curve, route = backup, served
            if check(brief, q, curve):
                raise ValueError("Bad curve after fallback")
            delivered[k] = (curve, route, observed)
        curve, route, issues = delivered[k]
        fallback = route != k
        forecasts[policy] = {
            "selected": k,
            "served": route,
            "issues": issues,
            "supported": bool(choice["supported"] and not fallback),
            "curve": {"time": q["time"], "targets": curve, "fallback": fallback},
        }
    return {"design": ids.content_hash(q), "forecasts": forecasts}


def predict(src: Sources, lock: str, ticket: str, reverse: bool = False) -> str:
    """Only blinded schedules reach the solver. A replay reverses both orders."""
    binding = ids.read(src.root / "lock.json", lock)
    if binding["runtime"] != runtime(src) or binding["phase"] != SEMANTICS:
        raise ValueError("Different runtime")
    models = decisions(src, binding["selection"])
    root = src.root / "requests"
    roster = ids.read(root / "manifest.json", ticket)
    if roster["lock"] != lock or set(roster["tasks"]) != set(models):
        raise ValueError("Incomplete or unrelated request ledger")
    output = src.root / "predictions"
    done = {}
    with _lock(output):
        for key in sorted(models, reverse=reverse):
            brief, item = models[key]
            request = ids.read(root / key / "questions.json", roster["tasks"][key])
            ids.exact(request, {"lock", "key", "request", ids.DIGEST})
            if (
                request["lock"] != lock
                or request["key"] != key
                or item[ids.DIGEST] != binding["tasks"][key]["selection"]
            ):
                raise ValueError("Mixed requests or decisions")
            check_questions(brief, item["packet"], request["request"])
            responses = {}
            for row in sorted(
                request["request"]["batch"], key=lambda v: v["slot"], reverse=reverse
            ):
                q = row["schedule"]
                (parent,) = api.predict_public(
                    src.original.replay / "parents" / key, item["parent"], [q]
                )
                responses[row["slot"]] = answer(brief, item, q, parent)
            payload = locks.plain(
                {
                    "lock": lock,
                    "key": key,
                    "request": request[ids.DIGEST],
                    "responses": responses,
                }
            )
            dest = output / key / "curves.json"
            done[key] = ids.write(dest, payload)[ids.DIGEST]
            print("Issued", key, len(responses), flush=True)
        if runtime(src) != binding["runtime"]:
            raise ValueError("Changed implementation during prediction")
        tag = ids.write(
            output / "manifest.json", {"lock": lock, "request": ticket, "tasks": done}
        )[ids.DIGEST]
        if reverse:
            ids.write(output / "replay.json", {"lock": lock, "predictions": tag})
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
    src = Sources.at(a.base, a.root)
    if a.mode == "freeze" and not (a.requests or a.reverse):
        print(freeze(src, a.pin))
    elif a.mode == "predict" and a.requests:
        print(predict(src, a.pin, a.requests, a.reverse))
    else:
        p.error("Freeze with a selection pin, predict with lock and request pins")


if __name__ == "__main__":
    cli()
