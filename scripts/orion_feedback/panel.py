"""Training-only complement experiment. Seal the whole prediction set before scoring."""

from __future__ import annotations

import argparse
import math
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
from scripts import orion_complements
from scripts.cross_response import parents
from scripts.forecast_all import reference
from scripts.graph_release import locks, release

from . import model

ARMS = ("linear", "additive", "modulated", "selected")


def _plan(root: Path, paths: list[Path]) -> tuple[str, dict]:
    cases = parents.manifest(paths)
    code = model.implementation() | {
        module.__name__: content_hash(Path(module.__file__).read_text())
        for module in (parents, release, orion_complements)
    }
    pin = locks.pin(
        root,
        {
            "cases": cases,
            "arms": list(ARMS),
            "objective": "post-start MSE / fit variance, equal event weights",
            "scope": "User-routed signed shared-preparation feedback packets only",
        },
        code,
    )
    return pin, cases


def _jobs(root, paths, pin, cases):
    return [
        (root, p, k, fold, pin)
        for p in sorted(paths)
        for k, fold in sorted(cases[p.name].items())
    ]


def _train(args):
    root, path, key, fold, pin = args
    destination = root / path.name / key
    text, rows = parents.complement(path, fold)

    def fit_all():
        scope = reference.roles(text, rows)
        _, target, s, _ = model.prepare(rows)
        if scope["domains"].get(target) not in (
            None,
            "unspecified",
            "unrestricted",
        ) or not set(rows[0]["inputs"]).issubset(scope["permitted"][target]):
            raise ValueError("Incompatible signed command contract")
        base = reference.fit(scope, rows)
        result = model.comparison(rows, checkpoint=destination / "fits")
        return {
            "fit": result,
            "linear": base,
            "public": fold["public"],
            "target": target,
            "sd": s["output"],
            "packet": path.name,
            "fold": key,
        }

    start = time.perf_counter()
    value = locks.stage(destination, "decision", pin, fit_all)
    if (
        value["public"] != fold["public"]
        or value["packet"] != path.name
        or value["fold"] != key
    ):
        raise ValueError("Wrong training complement")
    digest = sealed_read(destination / "decision.json")["artifact_sha256"]
    elapsed = time.perf_counter() - start
    print(
        f"{path.name} {key} {value['fit']['chosen']} {elapsed:.2f}s",
        flush=True,
    )
    return path.name, key, digest


def train(root: Path, paths: list[Path], workers: int = 1) -> dict:
    """Fit all parents independently. No cross-fold transfer or post-hoc selection."""
    if workers not in {1, 2, 3}:
        raise ValueError("Use one to three workers")
    with _lock(root):
        pin, cases = _plan(root, paths)
        jobs = _jobs(root, paths, pin, cases)
        result = {n: {} for n in cases}
        if workers == 1:
            records = list(map(_train, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                records = list(pool.map(_train, jobs))
        for name, key, digest in records:
            result[name][key] = digest
        if _plan(root, paths)[0] != pin:
            raise ValueError("Inputs or code changed")
        return sealed_write(root / "decisions.json", {"plan": pin, "records": result})


def _verified(root, paths):
    pin, cases = _plan(root, paths)
    decisions = sealed_read(root / "decisions.json")
    if decisions["plan"] != pin or cases.keys() != decisions["records"].keys():
        raise ValueError("Changed roster")
    out = {}
    for name, folds in cases.items():
        out[name] = {}
        if folds.keys() != decisions["records"][name].keys():
            raise ValueError("Incomplete roster")
        for key, fold in folds.items():
            v = sealed_read(root / name / key / "decision.json")
            if (
                v["artifact_sha256"] != decisions["records"][name][key]
                or v["plan"] != pin
                or v["value"]["public"] != fold["public"]
                or v["value"]["packet"] != name
                or v["value"]["fold"] != key
            ):
                raise ValueError("Changed decision")
            out[name][key] = v["value"]
    return cases, out, decisions["artifact_sha256"]


def _one(value, request):
    out = {}
    for arm in ARMS[:-1]:
        try:
            if arm == "linear":
                y = reference.predict(value["linear"], request)
            else:
                item = value["fit"]["models"][arm]
                if "failure" in item:
                    raise ValueError(item["failure"])
                y = model.predict(item, request)
            signal = y[value["target"]]
            if (
                len(signal) != len(request["time"])
                or not np.isfinite(signal).all()
                or signal[0] != request["initial"][value["target"]]
            ):
                raise ValueError("Invalid forecast")
            out[arm] = {"predicted": y}
        except (ArithmeticError, ValueError) as exc:
            out[arm] = {"error": str(exc)}
    out["selected"] = out[value["fit"]["chosen"]]
    return {"request": content_hash(request), "arms": out}


def freeze(root: Path, paths: list[Path]) -> dict:
    """Prediction sees only a command, grid and measured start."""
    with _lock(root):
        cases, decisions, pin = _verified(root, paths)
        records = {}
        for path in sorted(paths):
            name = path.name
            records[name] = {}
            _, rows = release.packet(path)
            designs = {r["trajectory_id"]: inputs(r) for r in rows}
            for k, fold in cases[name].items():
                for label in fold["omit"]:
                    request = designs[label]
                    v = decisions[name][k]
                    event = locks.stage(
                        root / name / k,
                        "event-" + content_hash(label),
                        pin,
                        partial(_one, v, request),
                    )
                    if event["request"] != content_hash(request):
                        raise ValueError("Changed schedule")
                    records[name][label] = {"fold": k, **event}
            if records[name].keys() != designs.keys():
                raise ValueError("Unaccounted schedule")
        return sealed_write(
            root / "predictions.json", {"decisions": pin, "records": records}
        )


def _summary(events: dict) -> dict:
    out = {}
    for arm in ARMS:
        xs = [
            row["nmse"][arm] for row in events.values() if row["nmse"][arm] is not None
        ]
        out[arm] = {
            "scored": len(xs),
            "expected": len(events),
            "mean": fmean(xs) if len(xs) == len(events) else None,
            "median": median(xs) if xs else None,
            "worst": max(xs, default=None),
            "wins_vs_linear": sum(
                row["nmse"][arm] < row["nmse"]["linear"]
                for row in events.values()
                if row["nmse"][arm] is not None and row["nmse"]["linear"] is not None
            ),
        }
    return out


def score(root: Path, paths: list[Path]) -> dict:
    """Post-initial scores are defined only for the presealed forecasts."""
    with _lock(root):
        locked = sealed_read(root / "predictions.json")
        cases, fitted, pin = _verified(root, paths)
        if locked["decisions"] != pin or cases.keys() != locked["records"].keys():
            raise ValueError("Unverified predictions")
        summaries = {}
        for path in sorted(paths):
            name = path.name
            forecasts = locked["records"][name]
            _, rows = release.packet(path)
            if set(forecasts) != {r["trajectory_id"] for r in rows}:
                raise ValueError("Incomplete set of predictions")
            events = {}
            for r in rows:
                label = r["trajectory_id"]
                forecast = forecasts[label]
                key = forecast["fold"]
                v = fitted[name][key]
                if (
                    label not in cases[name][key]["omit"]
                    or forecast["request"] != content_hash(inputs(r))
                    or forecast["arms"].keys() != set(ARMS)
                    or forecast["arms"]["selected"]
                    != forecast["arms"][v["fit"]["chosen"]]
                ):
                    raise ValueError("Misassigned forecast")
                target = v["target"]
                errors = {}
                for arm, item in forecast["arms"].items():
                    if "error" in item:
                        errors[arm] = None
                        continue
                    y = item["predicted"][target]
                    delta = (np.asarray(y[1:]) - r["targets"][target][1:]) / v["sd"]
                    loss = float(np.mean(delta**2))
                    if not math.isfinite(loss):
                        raise ValueError("Nonfinite loss")
                    errors[arm] = loss
                events[label] = {"fold": key, "nmse": errors}
            summaries[name] = {"events": events, "summary": _summary(events)}
        return sealed_write(
            root / "scores.json",
            {"predictions": locked["artifact_sha256"], "cases": summaries},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "freeze", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("public", type=Path, nargs="+")
    args = parser.parse_args()
    root = args.root.resolve()
    if any(
        root.is_relative_to(p.resolve()) or p.resolve().is_relative_to(root)
        for p in args.public
    ):
        raise ValueError("Keep output separate from the public packets")
    if args.stage == "fit":
        record = train(root, args.public, args.workers)
    else:
        record = {"freeze": freeze, "score": score}[args.stage](root, args.public)
    print(args.stage, record["artifact_sha256"])


if __name__ == "__main__":
    main()
