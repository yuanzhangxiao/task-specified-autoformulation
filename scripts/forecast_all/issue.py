"""Issue a complete numerical record on an outcome-free event schema."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from math import isfinite
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.cross_response import (
    api,
    audit,
    isolation,
    parents,
    policy,
    runtime,
    structure,
)
from scripts.graph_release import frozen, locks, precision, research

from . import fit, graph, history, prepare, reference, support


def identity() -> dict:
    return {
        "fitter": fit.identity(),
        "forecast": content_hash(Path(__file__).read_text()),
        "design": content_hash(Path(support.__file__).read_text()),
    }


def _numerical(root: Path, old: dict, report: dict, expected: str | None) -> dict:
    pin = sealed_read(root / "plan.json")
    out = sealed_read(root / "recommendation.json")
    if (
        (expected is not None and out["artifact_sha256"] != expected)
        or pin["code"] != fit.identity()
        or pin["runtime"] != _runtime()
        or pin["source"] != _source_identity()
        or pin["config"]
        != {"parent": old["artifact_sha256"], "public": report["public"]}
        or out["plan"] != pin["artifact_sha256"]
        or out["parent"] != old["artifact_sha256"]
        or out["public"] != report["public"]
        or out["scientific_report"] != report["artifact_sha256"]
        or out["scientific_review"] != report["scientific_review"]
        or out["original_route"] != report["route"]
        or out["original_action"] != report["action"]
        or out["training_only"] is not True
    ):
        raise ValueError("Unverified forecast recommendation")
    for key in ("reference", "continuation"):
        stage = sealed_read(root / (key + ".json"))
        if stage["plan"] != out["plan"] or stage["value"] != out[key]:
            raise ValueError("Different numerical continuation")
    if out["order"] != fit.preference(old, out["continuation"], out["reference"]):
        raise ValueError("Changed forecast order")
    return out


def context(root: Path, work: Path, expected: str | None = None) -> dict:
    """Bind both reports and independently verify each proposed replacement."""
    text, rows, old, report = prepare.source(work)
    out = _numerical(root, old, report, expected)
    study = work / "study"
    parent = sealed_read(study / "basis/public/fit/export.json")
    trial = sealed_read(study / "revision/decision.json")
    strict = sealed_read(study / "exact/isolated.json")
    parents.check(parent, out["public"], content_hash(frozen.implementation()))
    if (
        trial["artifact_sha256"] != old["revision"]
        or trial["parent"] != old["parent"]
        or trial["public"] != out["public"]
        or strict["artifact_sha256"] != old["strict"]
        or parent["artifact_sha256"] != old["parent"]
        or old["training_only"] is not True
    ):
        raise ValueError("Different graph parent")
    history.load(work, parent, text, rows)
    protected = api._recommend(parent, trial, strict, "exact")
    joint = policy.candidate(trial["experiment"])
    if old["choice"] != (protected["id"] if protected else None) or old[
        "chosen_model"
    ] != (protected["model"] if protected else None):
        raise ValueError("Unverified graph change")
    if (
        protected
        and not isolation.verify(
            parent["payload"]["choice"]["model"],
            protected["model"],
            protected["audit"],
            old["witness"]["target"],
        )["passed"]
    ):
        raise ValueError("Graph change moved protected outputs")
    if joint:
        structure.verify(joint["model"])
    return {
        "fit": out,
        "span": support.monitor([fit.inputs(r) for r in rows]),
        "parent": parent,
        "joint": joint,
        "strict": protected,
        "target": old["witness"]["target"] if old["witness"] else None,
    }


def _number(x) -> bool:
    return type(x) in (int, float) and isfinite(x)


def _vector(x, n: int) -> bool:
    return isinstance(x, list) and len(x) == n and all(_number(v) for v in x)


def validate(layout: dict, event: dict) -> None:
    """Check the public prediction interface before trying any model."""
    if not isinstance(event, dict) or event.keys() != {"time", *layout}:
        raise ValueError("Use input-only designs and measured starts")
    t = event["time"]
    if (
        not isinstance(t, list)
        or len(t) < 2
        or not _vector(t, len(t))
        or any(a >= b for a, b in itertools.pairwise(t))
    ):
        raise ValueError("Time must be finite and increasing")
    for k, names in layout.items():
        if not isinstance(event[k], dict) or sorted(event[k]) != names:
            raise ValueError(f"Expected declared channels in {k}")
        for x in event[k].values():
            valid = _number(x) if k in ("covariates", "initial") else _vector(x, len(t))
            if not valid:
                raise ValueError(f"Invalid {k} shape or value")


def _attempt(fn: Callable, event: dict, domains: dict) -> dict:
    """Account for a failed simulation without discarding other predictions."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            curve, info = fn()
        if (
            not isinstance(curve, dict)
            or curve.keys() != event["initial"].keys()
            or not all(_vector(z, len(event["time"])) for z in curve.values())
        ):
            raise ArithmeticError("Malformed or nonfinite rollout")
        warnings = set(info.get("warnings", [])) | set(
            graph.domain_issues([curve], domains)
        )
        return {
            "status": "forecast",
            "predicted": curve,
            **info,
            "warnings": sorted(warnings),
        }
    except (ArithmeticError, ValueError, RuntimeError) as exc:
        return {"status": "failed", "reason": str(exc)}


def _challenger(item: dict, e: dict) -> tuple[dict, dict]:
    pred = runtime.predict(item["model"], [e])
    audit._reported_domain(item["model"], pred)
    return pred[0], {}


def _evaluate(bundle: dict, event: dict) -> dict:
    data = bundle["fit"]
    domains = data["channel_scope"]["domains"]
    trials = {}

    def run(k, fn):
        trials[k] = _attempt(fn, event, domains)

    if data["original_route"] != "abstain":
        run("original", lambda: (frozen.predict(bundle["parent"], [event])[0], {}))
        if bundle["joint"]:
            run("joint_revision", lambda: _challenger(bundle["joint"], event))
        if bundle["strict"]:
            run("protected_revision", lambda: _challenger(bundle["strict"], event))
            old = trials["original"].get("predicted")
            new = trials["protected_revision"].get("predicted")
            if new is not None and (
                old is None
                or any(old[k] != new[k] for k in new if k != bundle["target"])
            ):
                trials["protected_revision"] = {
                    "status": "failed",
                    "reason": "Output preservation unverified",
                }
    elif data["continuation"]["selected"]:
        m = data["continuation"]["selected"]["model"]
        run(data["order"][0], lambda: graph.predict(m, event))
    if data["reference"]["model"] is not None:
        run(
            "response_reference",
            lambda: (reference.predict(data["reference"]["model"], event), {}),
        )
    else:
        trials["response_reference"] = {
            "status": "failed",
            "reason": data["reference"]["failure"],
        }
    run(
        "persistence",
        lambda: (
            {n: [x] * len(event["time"]) for n, x in event["initial"].items()},
            {},
        ),
    )
    return trials


def forecast(bundle: dict, event: dict) -> dict:
    """Only the forecast order and a numerical failure can change the source."""
    data = bundle["fit"]
    validate(data["layout"], event)
    trials = _evaluate(bundle, event)
    used = next(k for k in data["order"] if trials[k]["status"] == "forecast")
    design = research._warn(data["design"], event) | precision.ranges(
        data["coverage"], event
    )
    design["outside_joint_design"] = support.changed(bundle["span"], event)
    design["unvaried_in_training"] = [
        k
        for k in design["outside_signal_range"]
        if len(set(data["coverage"]["signals"][k]["range"])) == 1
    ]
    return {
        "design": content_hash(event),
        "method": used,
        "unassessed_domains": sorted(
            k
            for k in event["initial"]
            if data["channel_scope"]["domains"].get(k)
            not in {"positive", "nonnegative", "unrestricted"}
        ),
        "numerical_only": used != "original",
        "fallback_after_failure": used != data["order"][0],
        "support": design,
        "attempts": trials,
    }


def predict(bundle: dict, events: list[dict]) -> dict:
    """Return numerical forecasts and keep the complete scientific disclosure."""
    if not isinstance(events, list) or not events:
        raise ValueError("Need at least one input-only event")
    data = bundle["fit"]
    return locks.plain(
        {
            "recommendation": data["artifact_sha256"],
            "scientific_report": data["scientific_report"],
            "scientific_review": data["scientific_review"],
            "original_action": data["original_action"],
            "original_route": data["original_route"],
            "original_reason": data["original_reason"],
            "prior_cause": data["continuation"]["cause"],
            "training_warnings": (data["continuation"]["selected"] or {})
            .get("replay", {})
            .get("warnings", []),
            "order": data["order"],
            "channel_scope": data["channel_scope"],
            "scope": data["scope"],
            "forecasts": [forecast(bundle, e) for e in events],
        }
    )
