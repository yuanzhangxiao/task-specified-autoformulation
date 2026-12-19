"""End-to-end protected path using only a prompt and a fitting complement."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import integrated_forecast
from autoformalism.staged_topology import content_hash
from scripts import orion_fitting, orion_training

from . import locks, pool
from .topology import Graph

POLICY = {
    "protocol": "graph-protected-1",
    "parents": 2,
    "calls": 1500,
    "recovery": True,
}


def implementation() -> dict:
    return {
        "entry": locks.revision("protected"),
        "pipeline": orion_fitting.implementation(),
        "engine": orion_training._identity(pool.constructor_id()),
        "policy": POLICY,
    }


def review(model: dict, train: list[dict]) -> dict:
    """Recheck the effective fitted graph, after cancellations and recoveries."""
    raw = Graph.from_spec(model["spec"])
    active = frozenset(
        (u, v) for v, cols in model["fit"]["effective_sources"].items() for u in cols
    )
    if not active <= raw.edges:
        raise ValueError("Fitted equations gained an undeclared edge")
    fitted = Graph(raw.states, active, raw.initial)
    constraints = pool.compile_cuts(model["contract"], train)
    return {
        "admissible": constraints.admissible(fitted),
        "missing": [sorted(m) for m in constraints.missing(fitted)],
        "cuts": constraints.panel["cuts"],
        "inactive": sorted(raw.edges - active),
        "possible": sorted(fitted.support(frozenset(model["contract"]["targets"]))),
    }


def fit(root: Path, prompt: str, rows: list[dict]) -> dict:
    """Generate a frozen model or abstain. Do not score omitted outcomes here."""
    train = orion_training.public_rows(prompt, rows)
    with _lock(root):
        code = implementation()
        digest = locks.pin(root, {"public": content_hash([prompt, train])}, code)
        chosen = orion_fitting.fit_public(
            root / "fit",
            prompt,
            train,
            parents=POLICY["parents"],
            calls=POLICY["calls"],
            recovery=POLICY["recovery"],
            constructor=pool.generate,
            constructor_id=pool.constructor_id(),
        )
        selected = {k: chosen[k] for k in ("route", "model", "reason", "stage", "work")}
        audit = None
        if chosen["route"] != "abstain":
            audit = review(chosen["model"], train)
            if not audit["admissible"]:
                selected.update(
                    route="abstain",
                    model=None,
                    reason="effective graph fails public or conditional cuts",
                )
        if implementation() != code:
            raise ValueError("Implementation changed during fitting")
        joint = sealed_read(root / "fit/joint/decision.json")
        return sealed_write(
            root / "export.json",
            locks.plain(
                {
                    **selected,
                    "engine": "protected",
                    "plan": digest,
                    "public": content_hash([prompt, train]),
                    "fit_receipt": chosen["artifact_sha256"],
                    "disposition": chosen["joint_disposition"],
                    "initial": joint.get("id"),
                    "graph_review": audit,
                    "observation_scope": "training only",
                }
            ),
        )


def predict(export: dict, events: list[dict]) -> list[dict]:
    """Prediction cannot consume later target measurements."""
    if (
        export.get("engine") != "protected"
        or export.get("route") not in ("warning", "original")
        or not export.get("graph_review", {}).get("admissible")
        or content_hash({k: v for k, v in export.items() if k != "artifact_sha256"})
        != export.get("artifact_sha256")
    ):
        raise ValueError("Expected issued protected export")
    return integrated_forecast.predict(export["model"], events)
