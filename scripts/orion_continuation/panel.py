"""Freeze all same-equation forecasts before opening the training omissions."""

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
from scripts.orion_grouped import cold
from scripts.orion_grouped.panel import _record, _stage
from scripts.orion_nested.model import issue

from . import fit, run


def verify(root: Path, task: dict, expected: str):
    """Read only complete optimizer histories. No missing step may be recomputed."""
    original = task["parent"]
    family = task["family"]
    config = {
        "training": content_hash(task["rows"]),
        "family": family,
        "parent": content_hash(original),
        "starts": content_hash(task["starts"]),
        "policy": fit.POLICY,
    }
    pin = cold.check_plan(root, config, fit.identity())
    saved = sealed_read(root / "decision.json")
    if (
        saved["artifact_sha256"] != expected
        or saved["plan"] != pin
        or saved["original"] != original
        or saved["family"] != family
        or saved["training"] != config["training"]
        or len(saved["trials"]) != 4
        or len(saved["receipts"]) != 4
    ):
        raise ValueError("Unverified fit decision")
    for i, (trial, digest) in enumerate(
        zip(saved["trials"], saved["receipts"], strict=True)
    ):
        key = f"slot-{i}"
        receipt = sealed_read(root / (key + ".json"))
        if (
            receipt["artifact_sha256"] != digest
            or receipt["plan"] != content_hash([pin, key])
            or receipt["value"] != trial
            or trial["slot"] != key
        ):
            raise ValueError("Unverified restart")
        if "model" in trial:
            fit.change.verify(trial["model"], family)
            if any(
                trial["model"][k] != original[k]
                for k in (
                    "input",
                    "target",
                    "equations",
                    "scales",
                    "orientation",
                    "constraints",
                    "structure",
                )
            ):
                raise ValueError("Changed equation or roles")
    if not fit.select(original, saved["trials"]).items() <= saved.items():
        raise ValueError("Changed continuation rule")
    return saved


def endpoint(record, arm):
    i = record["slots"][arm]
    return record["original"] if i is None else record["trials"][i]["model"]


def _issue(record, request):
    items = {}
    for arm in fit.POLICY["controls"]:
        try:
            items[arm] = {
                "predicted": issue(endpoint(record, arm), request, record["family"])
            }
        except (ArithmeticError, ValueError) as exc:
            items[arm] = {"failure": str(exc)}
    return {"request": content_hash(request), "arms": items}


def _roster(a, indices):
    """Map omitted identifiers only after the complete prior decisions are sealed."""
    events = sealed_read(a.nested / "cold/plan.json")["config"]["public"]
    strict = sealed_read(a.parent / "plan.json")["config"]["tasks"]
    paths = {p.name: p for p in a.public}
    for mode, jobs in indices.items():
        for tag, key in jobs.items():
            name, part = tag.split("/")
            job = (events[name] if mode == "event" else strict[name]["parts"])[part]
            yield mode, tag, key, paths[name], job


def freeze(a, pin, roster, records, create):
    curves = {}
    for mode, tag, key, p, job in roster:
        ledger = curves.setdefault(mode, {})
        wanted = {
            r["trajectory_id"]: inputs(r)
            for r in release.packet(p)[1]
            if r["trajectory_id"] in job["omit"]
        }
        if sorted(wanted) != sorted(job["omit"]):
            raise ValueError("Request roster differs")
        events = {}
        for i, request in wanted.items():
            stamp = content_hash([pin, mode, tag, key, i, request])
            result = _stage(
                a.root / "issued" / mode / tag,
                "curve-" + content_hash(i),
                stamp,
                lambda r=records[key], q=request: _issue(r, q),
                create,
            )
            if result["request"] != content_hash(request) or set(result["arms"]) != set(
                fit.POLICY["controls"]
            ):
                raise ValueError("Unverified curve")
            events[i] = result
        ledger[tag] = events
    return _record(a.root / "predictions.json", {"plan": pin, "curves": curves}, create)


def stats(events):
    stats = {}
    for name in fit.POLICY["controls"]:
        values = [
            item["nmse"][name]
            for item in events.values()
            if item["nmse"][name] is not None
        ]
        stats[name] = {
            "expected": len(events),
            "coverage": len(values),
            "mean": fmean(values) if values and len(values) == len(events) else None,
            "median_scored": median(values) if values else None,
            "worst_scored": max(values, default=None),
        }
    return stats


def _check(record, item, row, original):
    """Check prediction identity and integrate each distinct locked endpoint."""
    req = inputs(row)
    if (
        item["request"] != content_hash(req)
        or original is None
        or item["arms"]["original"].get("predicted") != original
    ):
        raise ValueError("Prior nested prediction changed")
    target = record["original"]["target"]
    y = row["targets"][target]
    sd = record["original"]["scales"]["output"]
    scores = {}
    gaps = {}
    checked = {}
    for arm, value in item["arms"].items():
        if "failure" in value:
            scores[arm] = None
            continue
        curve = value["predicted"][target]
        if len(y) != len(curve) or y[0] != curve[0]:
            raise ValueError("Invalid start or grid")
        slot = record["slots"][arm]
        if slot not in checked:
            checked[slot] = replay.loop(
                endpoint(record, arm), req, inhibitor=record["family"] == "v4"
            )
        gaps[arm] = replay.difference(value["predicted"], checked[slot], {target: sd})[
            target
        ]
        scores[arm] = float(np.mean((np.subtract(y[1:], curve[1:]) / sd) ** 2))
        if not np.isfinite(scores[arm]):
            raise ValueError("Nonfinite score")
    return {"nmse": scores, "replay_sd": gaps}


def score(a, cfg, roster, records, frozen):
    earlier = {
        mode: sealed_read(folder / "panel/predictions.json")
        for mode, folder in (("event", a.nested), ("command", a.grouped))
    }
    result = {}
    for mode, tag, key, path, job in roster:
        old = earlier[mode]
        if old["decisions"] != cfg["choices"][mode]:
            raise ValueError("Unrelated baseline predictions")
        record = records[key]
        events = {}
        pack = result.setdefault(mode, {}).setdefault(
            path.name, {"events": {}, "parts": {}}
        )
        for r in release.packet(path)[1]:
            i = r["trajectory_id"]
            if i not in job["omit"]:
                continue
            original = (
                old["records"][path.name][i]["arms"]["nested"]
                if mode == "event"
                else old["records"][tag][i]["values"][record["family"]]
            )
            item = frozen["curves"][mode][tag][i]
            if i in pack["events"]:
                raise ValueError("Repeated omission")
            events[i] = _check(record, item, r, original.get("predicted"))
        pack["events"].update(events)
        pack["parts"][tag.split("/")[-1]] = {
            "slots": record["slots"],
            "family": record["family"],
            "summary": stats(events),
        }
    for packets in result.values():
        for pack in packets.values():
            pack["summary"] = stats(pack["events"])
    return sealed_write(
        a.root / "scores.json", {"frozen": frozen["artifact_sha256"], "results": result}
    )


def execute(a):
    """Both partitions must complete before any predictions, then any outcomes."""
    run.separate(a)
    with _lock(a.root):
        cfg, tasks = run.config(a)
        stamp = cold.check_plan(a.root, cfg, run.identity())
        saved = sealed_read(a.root / "decisions.json")
        if saved["plan"] != stamp or tasks.keys() != saved["records"].keys():
            raise ValueError("Unverified decisions")
        records = {
            k: verify(a.root / "fits" / k, task, saved["records"][k])
            for k, task in tasks.items()
        }
        code = {
            "solver": run.identity(),
            "evaluation": content_hash(Path(__file__).read_text()),
        }
        pin = locks.pin(
            a.root / "issued", {"decisions": saved["artifact_sha256"]}, code
        )
        roster = list(_roster(a, cfg["index"]))
        frozen = freeze(a, pin, roster, records, a.stage == "freeze")
        if a.stage == "freeze":
            return frozen
        return score(a, cfg, roster, records, frozen)


if __name__ == "__main__":
    parser = run.parser()
    parser.add_argument("--stage", required=True, choices=("freeze", "score"))
    arguments = parser.parse_args()
    print(arguments.stage, execute(arguments)["artifact_sha256"])
