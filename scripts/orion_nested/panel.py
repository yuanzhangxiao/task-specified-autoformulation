"""Seal all inner predictions, the training choices and then all outer forecasts."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean, median

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_release import locks, release
from scripts.orion_feedback.data import prepare

from . import model, scratch


def _cold(cold, paths):
    config, work = scratch.config(paths)
    pin = sealed_read(cold / "plan.json")
    expected = locks.plain(
        {
            "config": config,
            "code": scratch.identity(),
            "runtime": _runtime(),
            "source": _source_identity(),
            "training_only": True,
        }
    )
    complete = sealed_read(cold / "complete.json")
    if (
        pin["artifact_sha256"] != content_hash(expected)
        or complete["plan"] != pin["artifact_sha256"]
    ):
        raise ValueError("Unverified inner optimizer panel")
    fits = model.inner_fits(cold / "fits", work, complete["records"])
    return config, complete["artifact_sha256"], fits


def _ledger(root, paths, config, fits, pin, create):
    records = {}
    for p in paths:
        records[p.name] = {}
        for k, fold in config["public"][p.name].items():
            design = config["designs"][p.name][k]
            key = content_hash([pin, p.name, k, design])
            d = root / p.name / k
            if create:
                _, rows = parents.complement(p, fold)
                locks.stage(
                    d,
                    "inner",
                    key,
                    lambda rows=rows, design=design: model.inner_requests(
                        rows, design, fits
                    ),
                )
            stage = sealed_read(d / "inner.json")
            if stage["plan"] != key:
                raise ValueError("Mismatched inner prediction")
            records[p.name][k] = stage["value"]
    expected = locks.plain({"plan": pin, "predictions": records})
    if create:
        return sealed_write(root / "inner.json", expected)
    saved = sealed_read(root / "inner.json")
    if saved["artifact_sha256"] != content_hash(expected):
        raise ValueError("Inner forecast ledger differs")
    return saved


def _selection(root, paths, originals, config, ledger, create):
    records = {}
    for p in paths:
        records[p.name] = {}
        for k, fold in config["public"][p.name].items():
            _, rows = parents.complement(p, fold)
            outer = model.outer_fits(
                rows, {a: b / p.name / k / "fits" for a, b in originals.items()}
            )
            d = config["designs"][p.name][k]
            item = model.decide(rows, d, ledger["predictions"][p.name][k], outer)
            records[p.name][k] = item
    expected = {"inner": ledger["artifact_sha256"], "records": records}
    if create:
        return sealed_write(root / "decisions.json", expected)
    saved = sealed_read(root / "decisions.json")
    if saved["artifact_sha256"] != content_hash(expected):
        raise ValueError("Changed outer refit or selection")
    return saved


def _issue(item, request):
    out = {}
    for a in model.ARMS:
        try:
            out[a] = {"predicted": model.predict(item, request, policy=a)}
        except (ArithmeticError, ValueError) as exc:
            out[a] = {"error": str(exc)}
    return {"request": content_hash(request), "arms": out}


def _forecast(root, paths, cases, decisions, create):
    records = {}
    for p in paths:
        records[p.name] = {}
        requests = {r["trajectory_id"]: inputs(r) for r in release.packet(p)[1]}
        for k, fold in cases[p.name].items():
            item = decisions["records"][p.name][k]
            for i in fold["omit"]:
                req = requests[i]
                key = content_hash([decisions["artifact_sha256"], p.name, k, i, req])
                d = root / p.name / k
                slot = "forecast-" + content_hash(i)
                if create:
                    locks.stage(
                        d, slot, key, lambda item=item, req=req: _issue(item, req)
                    )
                saved = sealed_read(d / (slot + ".json"))
                if (
                    saved["plan"] != key
                    or saved["value"]["request"] != content_hash(req)
                    or set(saved["value"]["arms"]) != set(model.ARMS)
                ):
                    raise ValueError("Invalid outer forecast")
                records[p.name][i] = {"fold": k, **saved["value"]}
        if records[p.name].keys() != requests.keys():
            raise ValueError("Missing outer event")
    expected = {"decisions": decisions["artifact_sha256"], "records": records}
    if create:
        return sealed_write(root / "predictions.json", expected)
    saved = sealed_read(root / "predictions.json")
    if saved["artifact_sha256"] != content_hash(expected):
        raise ValueError("Changed outer forecast ledger")
    return saved


def describe(events):
    result = {}
    for a in model.ARMS:
        losses = [item["nmse"][a] for item in events.values()]
        scored = [d for d in losses if d is not None]
        result[a] = {
            "expected": len(events),
            "scored": len(scored),
            "mean": fmean(scored) if len(scored) == len(events) else None,
            "median_scored": median(scored) if scored else None,
            "worst_scored": max(scored, default=None),
        }
        for b in model.ARMS:
            changes = [
                e["nmse"][a] - e["nmse"][b]
                for e in events.values()
                if None not in (e["nmse"][a], e["nmse"][b])
            ]
            result[a][b] = {
                "paired": len(changes),
                "wins": sum(d < 0 for d in changes),
                "ties": sum(d == 0 for d in changes),
                "losses": sum(d > 0 for d in changes),
            }
    return result


def _score(root, paths, cases, forecasts):
    scores = {}
    for p in paths:
        rows = {r["trajectory_id"]: r for r in release.packet(p)[1]}
        events = {}
        for k, fold in cases[p.name].items():
            _, train = parents.complement(p, fold)
            _, target, s, _ = prepare(train)
            for i in fold["omit"]:
                outcome = rows[i]["targets"][target]
                item = forecasts["records"][p.name][i]
                if item["fold"] != k or item["request"] != content_hash(
                    inputs(rows[i])
                ):
                    raise ValueError("Changed outer event")
                nmse = {}
                for a, f in item["arms"].items():
                    if "error" in f:
                        nmse[a] = None
                        continue
                    y = f["predicted"][target]
                    if len(y) != len(outcome) or y[0] != outcome[0]:
                        raise ValueError("Wrong forecast length or start")
                    d = np.subtract(y[1:], outcome[1:]) / s["output"]
                    nmse[a] = float(np.mean(d * d))
                    if not np.isfinite(nmse[a]):
                        raise ValueError("Nonfinite prediction error")
                events[i] = {"fold": k, "nmse": nmse}
        if events.keys() != rows.keys():
            raise ValueError("Unscored event")
        scores[p.name] = {"events": events, "summary": describe(events)}
    return sealed_write(
        root / "scores.json",
        {"predictions": forecasts["artifact_sha256"], "cases": scores},
    )


def run(stage, root, paths, cold, originals):
    """Reverify optimizer inputs and the chain of all prior stages, never backfill."""
    if stage not in ("inner", "select", "freeze", "score"):
        raise ValueError("Unknown stage")
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in [*paths, cold, *originals.values()]
    ):
        raise ValueError("Use separate input and checkpoint directories")
    with _lock(root):
        code = model.identity()
        config, stamp, fits = _cold(cold, paths)
        pin = locks.pin(root, {"inner": stamp, "policy": scratch.POLICY}, code)
        ledger = _ledger(root, paths, config, fits, pin, stage == "inner")
        if stage == "inner":
            return ledger
        decisions = _selection(
            root, paths, originals, config, ledger, stage == "select"
        )
        if stage == "select":
            return decisions
        forecasts = _forecast(
            root, paths, config["public"], decisions, stage == "freeze"
        )
        if model.identity() != code:
            raise ValueError("Changed implementation")
        if stage == "freeze":
            return forecasts
        return _score(root, paths, config["public"], forecasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inner", "select", "freeze", "score"))
    for key in ("root", "cold", "v3", "v4"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("public", type=Path, nargs="+")
    args = parser.parse_args()
    item = run(
        args.stage, args.root, args.public, args.cold, {"v3": args.v3, "v4": args.v4}
    )
    print(args.stage, item["artifact_sha256"])
