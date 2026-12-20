"""Select one fully refitted family using only its inner prediction ledger."""

from __future__ import annotations

from math import isfinite
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.orion_feedback.data import prepare
from scripts.orion_feedback.model import _seal

from . import blocks, scratch

ARMS = ("v3", "v4", "risk", "nested")


def identity():
    return scratch.identity() | {
        "nested/" + p.name: content_hash(p.read_text())
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }


def inner_fits(root: Path, work: dict, receipts: dict):
    """Prove every numerical fit used only its own subset before using any model."""
    if work.keys() != receipts.keys():
        raise ValueError("Missing or additional inner fit")
    fits = {}
    for key, rows in work.items():
        if key != content_hash(rows) or receipts[key].keys() != scratch.FAMILIES.keys():
            raise ValueError("Invalid task or family")
        fits[key] = {}
        for family in scratch.FAMILIES:
            item = scratch.read(root / key / family, rows, family)
            if item["receipt"] != receipts[key][family]:
                raise ValueError("Changed inner optimizer receipt")
            fits[key][family] = item
    return fits


def issue(item: dict, req: dict, family: str):
    """Request one family forecast with measured initial value and check its grid."""
    if "failure" in item:
        raise ValueError(item["failure"])
    y = scratch.FAMILIES[family].predict(item, req)
    label = item["target"]
    if (
        set(y) != {label}
        or len(y[label]) != len(req["time"])
        or y[label][0] != req["initial"][label]
        or not np.isfinite(y[label]).all()
    ):
        raise ValueError("Invalid forecast")
    return y


def inner_requests(rows, design, fits):
    """Predict the omitted command using a fit whose receipt excludes its group."""
    if design["training"] != content_hash(rows):
        raise ValueError("Changed fitting events")
    data = {}
    for group, key in zip(design["blocks"], design["problems"], strict=True):
        fitrows = blocks.problem(blocks.complement(rows, group))
        if content_hash(fitrows) != key:
            raise ValueError("Wrong inner complement")
        sd = prepare(fitrows)[2]["output"]
        for g in group:
            for i in g["indices"]:
                req = blocks.request(inputs(rows[i]))
                forecasts = {}
                for name, record in fits[key].items():
                    try:
                        y = issue(record["model"], req, name)["output"]
                        forecasts[name] = {"curve": y}
                    except (ArithmeticError, ValueError) as exc:
                        forecasts[name] = {"failure": str(exc)}
                if str(i) in data:
                    raise ValueError("Reused inner omission")
                data[str(i)] = {
                    "problem": key,
                    "group": g["key"],
                    "sd": sd,
                    "request": content_hash(req),
                    "forecasts": forecasts,
                }
    if sorted([*map(int, data), *design["anchors"]]) != list(range(len(rows))):
        raise ValueError("Incomplete inner assignment")
    return data


def losses(rows, design, predictions):
    """Mean error within a command group, measured in its own complement variance."""
    if design["training"] != content_hash(rows):
        raise ValueError("Wrong inner scoring subset")
    stats = {}
    events = {}
    for b, (groups, key) in enumerate(
        zip(design["blocks"], design["problems"], strict=True)
    ):
        fitrows = blocks.problem(blocks.complement(rows, groups))
        if content_hash(fitrows) != key:
            raise ValueError("Changed fitting subset")
        sd = prepare(fitrows)[2]["output"]
        for group in groups:
            group_scores = {a: [] for a in scratch.FAMILIES}
            for i in group["indices"]:
                item = predictions[str(i)]
                req = blocks.request(inputs(rows[i]))
                if (
                    item["problem"] != key
                    or item["group"] != group["key"]
                    or item["sd"] != sd
                    or item["request"] != content_hash(req)
                    or item["forecasts"].keys() != scratch.FAMILIES.keys()
                ):
                    raise ValueError("Different inner forecast")
                observed = np.asarray(next(iter(rows[i]["targets"].values())))
                scores = {}
                for a, out in item["forecasts"].items():
                    if "failure" in out:
                        scores[a] = None
                    else:
                        curve = np.asarray(out["curve"])
                        if curve.shape != observed.shape or curve[0] != observed[0]:
                            raise ValueError("Forecast grid or start differs")
                        delta = (curve[1:] - observed[1:]) / sd
                        v = float(np.mean(delta**2))
                        if not isfinite(v):
                            raise ValueError("Nonfinite score")
                        scores[a] = v
                        group_scores[a].append(v)
                events[str(i)] = scores
            n = len(group["indices"])
            stats[group["key"]] = {
                "block": b,
                "count": n,
                "loss": {
                    a: (fmean(sorted(col)) if len(col) == n else None)
                    for a, col in group_scores.items()
                },
            }
    if predictions.keys() != events.keys() or len(stats) != sum(
        map(len, design["blocks"])
    ):
        raise ValueError("Unexpected forecast or repeated group")
    return stats, events


def select(groups: dict, risks: dict) -> dict:
    """One comparison per fitting subset. No fallback to an incomplete nested arm."""
    if not groups or set(risks) != set(scratch.FAMILIES):
        raise ValueError("Expected two families and at least one held command")
    if any(v is not None and (not isfinite(v) or v < 0.0) for v in risks.values()):
        raise ValueError("Invalid training risks")
    risk = min(
        (a for a in risks if risks[a] is not None),
        key=lambda a: (risks[a], a),
        default=None,
    )

    def rank(keys):
        scores = {}
        for a in risks:
            errors = [groups[g]["loss"][a] for g in keys]
            if any(x is not None and (not isfinite(x) or x < 0.0) for x in errors):
                raise ValueError("Invalid inner score")
            scores[a] = fmean(errors) if errors and None not in errors else None
        available = [a for a in risks if risks[a] is not None and scores[a] is not None]
        picked = min(available, key=lambda a: (scores[a], risks[a], a), default=None)
        return {"scores": scores, "selected": picked}

    main = rank(sorted(groups))
    checks = {k: rank(sorted(groups.keys() - {k})) for k in groups}
    return {
        "risk": risk,
        "nested": main["selected"],
        "scores": main["scores"],
        "remove_group": checks,
        "flips": sum(d["selected"] != main["selected"] for d in checks.values()),
    }


def decide(rows, design, predictions, outer):
    """Only the corresponding untouched refits are eligible for deployment."""
    groups, events = losses(rows, design, predictions)
    models = {a: m["model"] for a, m in outer.items()}
    risks = {
        a: None if "failure" in model else model["optimizer"]["selection"]["risk"]
        for a, model in models.items()
    }
    picked = select(groups, risks)
    choices = {a: (a if risks[a] is not None else None) for a in risks}
    choices.update({k: picked[k] for k in ("nested", "risk")})
    return _seal(
        {
            "protocol": scratch.POLICY["version"],
            "training": content_hash(rows),
            "inner": content_hash(predictions),
            "outer": {a: q["receipt"] for a, q in outer.items()},
            "models": models,
            "choices": choices,
            "risks": risks,
            "selection": picked,
            "groups": groups,
            "events": events,
            "anchors": design["anchors"],
        }
    )


def outer_fits(rows, paths):
    if set(paths) != set(scratch.FAMILIES):
        raise ValueError("Require both unchanged outer fit families")
    return {k: scratch.read(Path(p), rows, k) for k, p in paths.items()}


def fit(rows: list[dict], *, checkpoint: Path, outer: dict | None = None):
    """Fit cold inner complements, then select between untouched full-set fits."""
    root = Path(checkpoint)
    if outer and any(
        root.resolve().is_relative_to(Path(p).resolve())
        or Path(p).resolve().is_relative_to(root.resolve())
        for p in outer.values()
    ):
        raise ValueError("Keep existing outer fits in separate directories")
    with _lock(root):
        design, work = scratch.design(rows)
        config = {"design": design, "policy": scratch.POLICY}
        code = identity()
        pin = locks.pin(root, config, code)
        receipts = scratch.train(root / "cold", work, 1)
        cold = inner_fits(root / "cold", work, receipts)
        ledger = locks.stage(
            root,
            "inner",
            content_hash([pin, receipts]),
            lambda: inner_requests(rows, design, cold),
        )
        if outer is None:
            outer = {family: root / "outer" / family for family in scratch.FAMILIES}
            for a, m in scratch.FAMILIES.items():
                m.comparison(rows, checkpoint=outer[a])
        originals = outer_fits(rows, outer)
        result = decide(rows, design, ledger, originals)
        decision = locks.stage(root, "choice", pin, lambda: result)
        if identity() != code or decision != result:
            raise ValueError("Changed fitting code or inputs")
        return decision


def predict(bundle: dict, request: dict, *, policy: str = "nested"):
    if (
        policy not in ARMS
        or bundle.get("protocol") != scratch.POLICY["version"]
        or bundle.get("artifact_sha256")
        != content_hash({k: v for k, v in bundle.items() if k != "artifact_sha256"})
    ):
        raise ValueError("Unknown policy or invalid nested selection seal")
    family = bundle["choices"][policy]
    if family is None:
        raise ValueError("No eligible complete family")
    return issue(bundle["models"][family], request, family)
