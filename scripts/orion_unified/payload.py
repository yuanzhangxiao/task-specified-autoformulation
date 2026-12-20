"""Resolve a specific numerical attempt, preserving registered selection bindings."""

from __future__ import annotations

from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import pipeline
from scripts.cross_response import isolation, structure
from scripts.graph_release import release
from scripts.peak_preservation import fit as preservation

RECOVERED = {"refined_checkpoint", "saved_fit", "additional_fit"}
REVISIONS = {"joint_revision", "protected_revision"}


def checked(bundle: tuple) -> tuple:
    """Check cross-links. Input must have been obtained with policy.restore."""
    base, proposal, selection = bundle
    panel = base["decision"]
    ctx = base["ctx"]
    fit = ctx["fit"]
    parent = ctx["parent"]
    for item in (panel, fit, proposal, selection, parent):
        if (
            not release._verified(item)
            or item["public"] != panel["public"]
            or item["training_only"] is not True
        ):
            raise ValueError("Unverified or mismatched training record")
    if (
        selection["parent"] != panel["artifact_sha256"]
        or selection["compact"] != proposal["artifact_sha256"]
        or panel["previous"] != fit["artifact_sha256"]
        or panel["scientific_report"] != fit["scientific_report"]
        or fit["original_route"] != parent["route"]
    ):
        raise ValueError("Changed upstream decisions")
    return base, proposal, selection


def get(bundle: tuple, method: str) -> dict:
    """Export only available, named single attempts. Never change the method."""
    base, proposal, choice = bundle
    ctx = base["ctx"]
    fit = ctx["fit"]
    parent = ctx["parent"]
    panel = base["decision"]
    if method == "persistence":
        return {"targets": fit["layout"]["initial"]}
    if method == "response_reference" and fit["reference"]["model"] is not None:
        return fit["reference"]["model"]
    if (
        method in RECOVERED
        and fit["order"][0] == method
        and parent["route"] == "abstain"
    ):
        return fit["continuation"]["selected"]["model"]
    if parent["route"] != "abstain":
        if method == "original":
            return parent
        if method in REVISIONS:
            trial = ctx["strict" if method == "protected_revision" else "joint"]
            if not trial:
                raise ValueError("Missing revision")
            candidate = trial["model"]
            structure.verify(candidate)
            prior = parent["payload"]["choice"]["model"]
            if candidate["contract"] != prior["contract"]:
                raise ValueError("Changed revision contract")
            if method == "joint_revision":
                return {"candidate": candidate}
            if not isolation.verify(prior, candidate, trial["audit"], ctx["target"])[
                "passed"
            ]:
                raise ValueError("Unverified protection")
            return {"candidate": candidate, "parent": parent, "target": ctx["target"]}
    if method == choice["name"] and method in {"cycle", "compact"}:
        if method == "compact":
            slot = proposal["choices"]["protected"]
            if proposal["trials"][slot]["model"] != choice["model"]:
                raise ValueError("Different compact fit")
        return choice["model"]
    if method == "oscillator" and base["stable"]:
        if panel["stable"] != content_hash({"model": base["stable"], "reason": None}):
            raise ValueError("Changed oscillator")
        return base["stable"]
    if method in {"balance", "feedback"}:
        graph = base["graph"]
        pipeline.check(graph)
        if (
            graph["artifact_sha256"] == panel["graph"]
            and graph["status"] == "graph"
            and graph["projection"]["contract"]["family"] == method
        ):
            return graph
    if method == "protected_response" and base["edit"] and base["edit"].get("choice"):
        edit = base["edit"]
        preservation.check(edit)
        if panel["edit"] != edit["artifact_sha256"]:
            raise ValueError("Different response fit")
        return {k: edit[k] for k in ("affine", "driver", "choice", "domains")} | {
            "solution": {k: edit["solution"][k] for k in ("kind", "fit")}
        }
    raise ValueError(f"Unavailable single method {method!r}")
