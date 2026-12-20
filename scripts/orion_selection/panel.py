"""A public-training panel with distinct choices, frozen predictions, and scoring."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import fmean, median

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_release import locks, release

from . import base, select

ARMS = (*select.ALL, "v1", *select.PRODUCTS)


def _plan(root, paths):
    snapshots = parents.manifest(paths)
    pin = locks.pin(
        root,
        {"outer": snapshots, "arms": list(ARMS), "policy": base.POLICY},
        select.identity() | {"panel": content_hash(Path(__file__).read_text())},
    )
    return pin, snapshots


def _decision(root, name, key):
    return root / "nested" / name / key


def _fit(job):
    root, path, key, fold = job
    name = path.name
    _, rows = parents.complement(path, fold)
    start = time.perf_counter()
    item = select.resolve(
        rows,
        _decision(root, name, key),
        root / "original" / name / key,
        root / "phase" / name / key,
    )
    elapsed = time.perf_counter() - start
    print(name, key, f"{elapsed:.2f}s", flush=True)
    return name, key, item["artifact_sha256"]


def train(root: Path, paths: list[Path], workers: int) -> dict:
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in paths
    ):
        raise ValueError("Require separate output and packet roots")
    with _lock(root):
        pin, outer = _plan(root, paths)
        parents_fit = base.run(root / "original", paths, workers)
        jobs = [
            (root, p, key, fold)
            for p in sorted(paths)
            for key, fold in sorted(outer[p.name].items())
        ]
        if workers == 1:
            result = list(map(_fit, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                result = list(pool.map(_fit, jobs))
        if pin != _plan(root, paths)[0]:
            raise ValueError("Changed selection pipeline")
        roster = {k: {} for k in outer}
        for name, key, digest in result:
            roster[name][key] = digest
        return sealed_write(
            root / "decisions.json",
            {
                "plan": pin,
                "records": roster,
                "original": parents_fit["artifact_sha256"],
            },
        )


def _load(root, paths):
    pin, outer = _plan(root, paths)
    choices = sealed_read(root / "decisions.json")
    original = sealed_read(root / "original" / "fits.json")
    if (
        pin != choices["plan"]
        or set(outer) != set(choices["records"])
        or choices["original"] != original["artifact_sha256"]
    ):
        raise ValueError("Changed panel or parent receipt")
    decisions = {}
    for p in paths:
        n = p.name
        decisions[n] = {}
        if set(outer[n]) != set(choices["records"][n]):
            raise ValueError("Changed complement list")
        for k, fold in outer[n].items():
            _, rows = parents.complement(p, fold)
            data = sealed_read(_decision(root, n, k) / "decision.json")["value"]
            payload = {k: v for k, v in data.items() if k != "artifact_sha256"}
            if (
                content_hash(payload) != data["artifact_sha256"]
                or data["artifact_sha256"] != choices["records"][n][k]
                or data["code"] != content_hash(select.identity())
                or data["training"] != content_hash(rows)
                or select.decide(data["evidence"]["scores"], data["models"])
                != data["choices"]
            ):
                raise ValueError("Missing or changed nested fits")
            for slot, record in data["evidence"]["records"].items():
                raw = sealed_read(root / "original" / n / k / slot / "fit.json")
                rotor = sealed_read(root / "phase" / n / k / slot / "fit.json")["value"]
                v = raw["value"]
                value = {**v, "models": v["models"] | {"phase": rotor}}
                if raw["artifact_sha256"] != original["records"][
                    f"{n}/{k}/{slot}"
                ] or record["value"] != content_hash(value):
                    raise ValueError("Nested constituent changed")
                if record["optimizer"] != select.history(
                    root / "original" / n / k / slot,
                    root / "phase" / n / k / slot,
                    value,
                ):
                    raise ValueError("Nested optimizer history changed")
            decisions[n][k] = data
    return outer, decisions, choices["artifact_sha256"]


def _routes(d):
    return {k: k for k in select.ALL} | {"v1": d["original"]} | d["choices"]


def _forecasts(bundle, request):
    trials = {}
    for a in select.ALL:
        try:
            y = select.dispatch(a, bundle["models"][a], request, bundle["target"])
            trials[a] = {"predicted": y}
        except (ValueError, ArithmeticError) as exc:
            trials[a] = {"error": str(exc)}
    return {"input": content_hash(request), "routes": _routes(bundle), "trials": trials}


def freeze(root: Path, paths: list[Path]) -> dict:
    with _lock(root):
        outer, decisions, parent = _load(root, paths)
        records = {}
        for p in sorted(paths):
            n = p.name
            designs = {r["trajectory_id"]: inputs(r) for r in release.packet(p)[1]}
            records[n] = {}
            for k, fold in outer[n].items():
                bundle = decisions[n][k]
                for label in fold["omit"]:
                    req = designs[label]
                    result = locks.stage(
                        root / "forecasts" / n / k,
                        content_hash(label),
                        parent,
                        partial(_forecasts, bundle, req),
                    )
                    if result["input"] != content_hash(req) or result[
                        "routes"
                    ] != _routes(bundle):
                        raise ValueError("Changed forecast design or routing")
                    records[n][label] = {"fold": k, **result}
            if records[n].keys() != designs.keys():
                raise ValueError("Incomplete design coverage")
        return sealed_write(
            root / "predictions.json", {"decisions": parent, "records": records}
        )


def _describe(events):
    out = {}
    for arm in ARMS:
        xs = [r[arm] for r in events.values() if r[arm] is not None]
        paired = [
            r[arm] - r["linear"]
            for r in events.values()
            if r[arm] is not None and r["linear"] is not None
        ]
        out[arm] = {
            "expected": len(events),
            "scored": len(xs),
            "mean": fmean(xs) if len(xs) == len(events) else None,
            "median_scored": median(xs) if xs else None,
            "worst_scored": max(xs, default=None),
            "paired_linear": len(paired),
            "wins": sum(x < 0 for x in paired),
            "losses": sum(x > 0 for x in paired),
        }
    return out


def score(root: Path, paths: list[Path]) -> dict:
    with _lock(root):
        frozen = sealed_read(root / "predictions.json")
        outer, decisions, parent = _load(root, paths)
        if frozen["decisions"] != parent or frozen["records"].keys() != outer.keys():
            raise ValueError("Expected sealed predictions for all outer folds")
        results = {}
        for p in paths:
            name = p.name
            records = frozen["records"][name]
            rows = release.packet(p)[1]
            if set(records) != {r["trajectory_id"] for r in rows}:
                raise ValueError("Missing event")
            events = {}
            for r in rows:
                i = r["trajectory_id"]
                event = records[i]
                k = event["fold"]
                bundle = decisions[name][k]
                if (
                    i not in outer[name][k]["omit"]
                    or event["input"] != content_hash(inputs(r))
                    or event["routes"] != _routes(bundle)
                    or set(event["trials"]) != set(select.ALL)
                ):
                    raise ValueError("Misassigned request or model")
                sd = sealed_read(root / "original" / name / k / "refit" / "fit.json")[
                    "value"
                ]["sd"]
                losses = {}
                for arm, trial in event["trials"].items():
                    if "error" in trial:
                        losses[arm] = None
                        continue
                    n = bundle["target"]
                    err = (
                        np.subtract(r["targets"][n][1:], trial["predicted"][n][1:]) / sd
                    )
                    losses[arm] = float(err @ err / len(err))
                events[i] = {
                    key: losses[a] if a else None for key, a in event["routes"].items()
                }
            results[name] = {"events": events, "summary": _describe(events)}
        return sealed_write(
            root / "scores.json",
            {"predictions": frozen["artifact_sha256"], "cases": results},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "freeze", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("public", nargs="+", type=Path)
    args = parser.parse_args()
    if any(
        args.root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(args.root.resolve())
        for p in args.public
    ):
        raise ValueError("Keep output separate from public packets")
    if args.stage == "fit":
        data = train(args.root, args.public, args.workers)
    else:
        data = {"freeze": freeze, "score": score}[args.stage](args.root, args.public)
    print(args.stage, data["artifact_sha256"])
