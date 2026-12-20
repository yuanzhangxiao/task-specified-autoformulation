"""Bind unchanged external refits to independent inner prediction records."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.graph_choice import selection
from scripts.graph_extrapolation import plateau, train
from scripts.orion_nested import model

from . import cold


def inner(root: Path, schema: dict, work: dict) -> tuple[str, dict]:
    """Verify all inner problems and both family optimizations from disk."""
    stamp = cold.check_plan(root, schema, cold.identity())
    saved = sealed_read(root / "complete.json")
    table = saved["records"]
    if saved["plan"] != stamp or work.keys() != table.keys():
        raise ValueError("Different inner fitting plan or tasks")
    fits = {}
    for key, rows in work.items():
        if key != content_hash(rows) or table[key].keys() != cold.KINDS.keys():
            raise ValueError("Wrong task or missing alternative")
        fits[key] = {}
        for arm in cold.KINDS:
            item = cold.read(root / "fits" / key / arm, rows, arm)
            if item["receipt"] != table[key][arm]:
                raise ValueError("Changed numerical receipt")
            fits[key][arm] = item
    return saved["artifact_sha256"], fits


def verify_sources(
    parent: Path, supplement: Path, paths: list[Path], schema: dict, plans: dict
):
    """Authenticate completed parent ledgers without invoking any upstream writer."""
    stamp = schema["outer"]
    base = {}
    for tag, scope in schema["scopes"].items():
        if "excluded" in scope:
            continue
        name, fold = tag.split("/")
        public = plans[name]["parts"][fold]["public"]
        subset = parent / tag
        item = sealed_read(subset / "selection/choice.json")
        original = sealed_read(subset / "panel/decision.json")
        if (
            not item["training_only"]
            or not original["training_only"]
            or original["public"] != public
            or item["public"] != public
            or item["parent"] != original["artifact_sha256"]
        ):
            raise ValueError("Different upstream fitting subset")
        ids = {k: item[k] for k in ("public", "parent", "compact")}
        if (
            cold.check_plan(subset / "selection", ids, train.policy.identity())
            != item["plan"]
        ):
            raise ValueError("Unbound outer selection")
        base[tag] = item["artifact_sha256"]
    if not any(s.get("mode") == "segment" for s in schema["scopes"].values()):
        return {"base": base}, {}
    cold.check_plan(
        supplement, sealed_read(parent / "plan.json")["config"], train.identity()
    )
    evidence = {tag: e for tag, _, e in plateau.jobs(paths, plans)}
    key = cold.check_plan(
        supplement / "training",
        {"plan": stamp, "evidence": evidence},
        plateau.identity(),
    )
    saved = sealed_read(supplement / "families.json")
    if saved["training"] != key or set(saved["records"]) != {
        f"{tag}/{name}" for tag in evidence for name in cold.KINDS.values()
    }:
        raise ValueError("Different segment refits")
    return {
        "base": base,
        "segment": saved["artifact_sha256"],
    }, saved["records"]


def outer(parent, supplement, tag, rows, mode, records):
    """Read the stable models only, never request a new fit on the parent."""
    if mode != cold.design.evidence(rows) or not mode:
        raise ValueError("Incorrect outer eligibility")
    decision = sealed_read(parent / tag / "panel/decision.json")
    if mode == "segment":
        if not plateau.gate({"decision": decision}):
            raise ValueError("Unrelated prior abstention")
        paths = {arm: supplement / tag / name for arm, name in cold.KINDS.items()}
        for arm, path in paths.items():
            comparison = sealed_read(path / "comparison.json")["value"]
            if content_hash(comparison) != records[f"{tag}/{cold.KINDS[arm]}"]:
                raise ValueError("Different supplemental fit")
    else:
        paths = {
            "v3": parent / tag / "panel/oscillator",
            "v4": parent / tag / "selection/cycle",
        }
    fits = {a: cold.read(path, rows, a) for a, path in paths.items()}
    if mode == "whole":
        first = sealed_read(parent / tag / "panel/feedback.json")
        other = sealed_read(parent / tag / "selection/choice.json")
        if (
            decision["order"][0] != "oscillator"
            or first["plan"] != decision["plan"]
            or decision["stable"] != content_hash(first["value"])
            or first["value"]["model"] != fits["v3"]["model"]
            or other["parent"] != decision["artifact_sha256"]
            or other["name"] != "cycle"
            or other["model"] != fits["v4"]["model"]
        ):
            raise ValueError("Incorrect original graph or optimizer association")
    return fits


def decide(rows: list[dict], scope: dict, ledger: dict, fits: dict) -> dict:
    """Use the previous complete-group ranking or label the explicit fallback."""
    if set(fits) != set(cold.KINDS) or "excluded" in scope:
        raise ValueError("Invalid candidate scope")
    models = {a: v["model"] for a, v in fits.items()}
    risks = {
        a: None if "failure" in m else selection.risk(m)["risk"]
        for a, m in models.items()
    }
    best = min(
        (a for a, r in risks.items() if r is not None),
        key=lambda a: (risks[a], a),
        default=None,
    )
    fallback = scope.get("fallback")
    if fallback:
        if ledger or "design" in scope:
            raise ValueError("Unexpected inner predictions for fallback")
        selected = {"nested": None, "risk": best, "scores": {}}
        groups, events = {}, {}
    else:
        result = model.decide(rows, scope["design"], ledger, fits)
        selected = result["selection"]
        groups, events = result["groups"], result["events"]
        if selected["risk"] != best:
            raise ValueError("Training risk comparator changed")
        if selected["nested"] is None:
            fallback = "No complete inner comparison"
    choices = {a: a if risks[a] is not None else None for a in risks}
    choices.update(risk=best, nested=best if fallback else selected["nested"])
    return {
        "mode": scope["mode"],
        "training": content_hash(rows),
        "receipts": {a: v["receipt"] for a, v in fits.items()},
        "models": models,
        "risks": risks,
        "selection": selected,
        "fallback": fallback,
        "choices": choices,
        "groups": groups,
        "events": events,
    }
