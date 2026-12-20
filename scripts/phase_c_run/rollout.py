"""Outcome-free prediction and all-model replay, with explicit numerical fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import issue, support
from scripts.graph_release import locks, precision, research

from . import decision, realize


def identity() -> dict:
    return {
        "decision": decision.identity(),
        "predict": content_hash(Path(__file__).read_text()),
        "support": content_hash(Path(support.__file__).read_text()),
    }


def _flags(design: dict, request: dict) -> dict:
    span = {
        k: info | {"basis": np.asarray(info["basis"])}
        for k, info in design["span"].items()
    }
    report = research._warn(design["space"], request) | precision.ranges(
        design["coverage"], request
    )
    report["outside_joint_design"] = support.changed(span, request)
    signals = design["coverage"]["signals"]
    report["unvaried_in_training"] = [
        k for k in report["outside_signal_range"] if len(set(signals[k]["range"])) == 1
    ]
    return report


def route(item: dict, models: dict, request: dict, *, compare: bool = False) -> dict:
    """Try the recommendation first. A scoring function is not an argument."""
    order = item["order"]
    first = models[order[0]]
    issue.validate(first["layout"], request)
    flags = _flags(item["design"], request)
    chosen = None
    attempts = {}
    for method in order:
        model = models[method]
        if model["layout"] != first["layout"] or model["domains"] != first["domains"]:
            raise ValueError("Incompatible forecast roles")
        try:
            predicted = realize.predict(model, [request])[0]
        except (
            ValueError,
            ArithmeticError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as exc:
            attempts[method] = {"status": "failed", "reason": str(exc)}
            continue
        attempts[method] = {
            "status": "forecast",
            "predicted": predicted,
            "warnings": [],
        }
        if chosen is None:
            chosen = method
            if not compare:
                break
    if chosen is None:
        raise ValueError("No numerical trajectory consistent with measured starts")
    return {
        "design": content_hash(request),
        "method": chosen,
        "model": models[chosen]["artifact_sha256"],
        "fallback": chosen != order[0],
        "flags": flags,
        "attempts": attempts,
    }


def predict(directory: Path, requests: list[dict], expected: str | None = None) -> dict:
    """Replay the portable recommendation with no fitting directory."""
    if not isinstance(requests, list) or not requests:
        raise ValueError("Expected a list of prediction requests")
    item, models = decision.load(directory, expected)
    results = []
    for request in requests:
        r = route(item, models, request)
        k = r["method"]
        attempts = r.pop("attempts")
        results.append(
            r
            | {
                "predicted": attempts.pop(k)["predicted"],
                "failures": attempts,
                "review": item["reviews"][k],
            }
        )
    return locks.plain({"decision": item["artifact_sha256"], "predictions": results})


def batch(root: Path, directory: Path, expected: str, requests: list[dict]) -> dict:
    """Evaluate the complete prior order for a development comparison only."""
    item, models = decision.load(directory, expected)
    if not requests:
        raise ValueError("Empty rehearsal")
    with _lock(root):
        code = identity()
        pin = locks.pin(
            root, {"decision": expected, "designs": content_hash(requests)}, code
        )
        records = []
        for i, req in enumerate(requests):
            rec = locks.stage(
                root,
                f"event-{i}",
                pin,
                lambda r=req: route(item, models, r, compare=True),
            )
            if rec["design"] != content_hash(req):
                raise ValueError("Changed forecast design")
            records.append(rec)
        if identity() != code:
            raise ValueError("Changed forecast implementation")
        return sealed_write(
            root / "issued.json",
            {"plan": pin, "decision": expected, "records": records},
        )
