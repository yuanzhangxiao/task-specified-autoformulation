"""Reconstruct actual event routes before crediting any individual equation.

Only the fitting verifier receives the original comparative batch. Deployment
uses the same first-valid rule with a schedule alone, even for seen designs.
"""

from __future__ import annotations

from math import isclose

from autoformalism.staged_topology import content_hash
from scripts.forecast_all import issue as designs
from scripts.formal_evaluation import issue
from scripts.graph_release import locks
from scripts.phase_c_run import realize, rollout
from scripts.protected_rehearsal import predict as protected


def adapter(record: dict) -> bool:
    """Exactly the equation support test of protected_rehearsal.run.case."""
    return "variables" in record["equations"] or record["method"] in {
        "balance",
        realize.LOOP,
        realize.GAIN,
    }


def _check(event: dict, record: dict, result: dict) -> None:
    """Check all grid values and every declared measured initial reading."""
    issue._check(result, event, record["domains"])
    for key in record["measured_starts"]:
        if not isclose(
            event["initial"][key],
            result["predicted"][key][0],
            abs_tol=1e-9,
            rel_tol=1e-10,
        ):
            raise ValueError("Route changed a measured initial value")


def _prefix(record: dict, order: list[str], complete: bool) -> dict:
    """Keep only the actually tried prefix. Never switch on quality of a curve."""
    if record["method"] not in order or len(set(order)) != len(order):
        raise ValueError("Unregistered or repeated route")
    pos = order.index(record["method"])
    attempts = record["attempts"]
    if set(attempts) != set(order if complete else order[: pos + 1]):
        raise ValueError("Incomplete or extended attempts")
    if (
        record["fallback"] is not (pos > 0)
        or attempts[order[pos]]["status"] != "forecast"
        or any(attempts[n]["status"] != "failed" for n in order[:pos])
    ):
        raise ValueError("Route is not the first successful attempt")
    return {n: attempts[n] for n in order[: pos + 1]}


def _canonical(record: dict, features: dict, allowed: bool) -> dict:
    """Keep the scientific review as provenance only, never confer credit."""
    eligible = bool(allowed and not record["fallback"])
    return locks.plain(
        {
            "method": record.get("method"),
            "primary": record.get("primary"),
            "model": record["model"],
            "design": record["design"],
            "fallback": record["fallback"],
            "flags": record["flags"],
            "predicted": record["predicted"],
            "review_digest": content_hash(record["review"]),
            "scientific_eligible": eligible,
            "scientific_conclusion": "unresolved" if eligible else "unassessed",
            **features,
        }
    )


def original(
    item: dict,
    models: dict,
    event: dict,
    *,
    allowed: bool,
    archived: dict | None = None,
) -> dict:
    """Validate a fresh singleton against the original event, not the first model."""
    order = item["order"]
    row = locks.plain(rollout.route(item, models, event))
    prefix = _prefix(row, order, False)
    method = row["method"]
    if row["model"] != models[method]["artifact_sha256"]:
        raise ValueError("Unbound route model")
    if archived is not None:
        expected = archived | {"attempts": _prefix(archived, order, True)}
        if content_hash(row) != content_hash(expected):
            raise ValueError("Fitting route, design, failures or curve changed")
    outcome = row | {
        "predicted": prefix.pop(method)["predicted"],
        "review": item["reviews"][method],
    }
    _check(event, models[method], outcome)
    return _canonical(outcome, {"failures": prefix}, allowed)


def fitting(
    item: dict, models: dict, requests: list[dict], history: dict, forecast_digest: str
) -> tuple[str, list[dict]]:
    """Recover a single equation only if it served every fitting request."""
    if not requests or item["artifact_sha256"] != history["decision"]:
        raise ValueError("Wrong decision or empty fitting comparison")
    results = [
        original(item, models, q, allowed=False, archived=raw)
        for q, raw in zip(requests, history["records"], strict=True)
    ]
    if content_hash([content_hash(x["predicted"]) for x in results]) != forecast_digest:
        raise ValueError("Routed training curve digest changed")
    if adapter(models[item["order"][0]]) and all(not x["fallback"] for x in results):
        for result in results:
            result.update(scientific_eligible=True, scientific_conclusion="unresolved")
        return "equation", results
    return "numerical_only", results


def revised(bundle: tuple, event: dict, *, allowed: bool) -> dict:
    """Use the original protected integration, including its numerical fallback."""
    saved, item, models, _ = bundle
    designs.validate(models[item["order"][0]]["layout"], event)
    if saved["primary"] is None:
        return original(item, models, event, allowed=allowed)
    if not allowed:
        raise ValueError("No shared equation for a protected revision")
    out = locks.plain(protected.one(*bundle, event))
    method = out.get("method")
    if out["fallback"]:
        base = original(item, models, event, allowed=False)
        if (
            method != base["method"]
            or out["primary"] is not None
            or out["model"] != base["model"]
            or content_hash(out["predicted"]) != content_hash(base["predicted"])
            or out["review"] != item["reviews"][method]
            or out.get("failure") is None
        ):
            raise ValueError("Inconsistent revision fallback")
        info = {"failure": out["failure"], "failures": base["failures"]}
    else:
        method = item["order"][0]
        if (
            out["primary"] != saved["primary"]["choice"]
            or out["model"] != content_hash(saved["primary"])
            or out["review"] != saved["graph"]
            or out.get("method") is not None
        ):
            raise ValueError("Unexpected revision or model")
        info = {"gap": out["gap"], "failures": {}}
    _check(event, models[method], out)
    return _canonical(out, info, allowed)
