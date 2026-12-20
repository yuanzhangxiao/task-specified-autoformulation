"""Compose the public graph search, conditional construction and response revision.

Nothing outside a single fitting subset is an input to choose(). Its numerical
choice never overrides the original scientific report.
"""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_training
from scripts.automatic_graphs import pipeline
from scripts.forecast_all import fit, issue, prepare, score
from scripts.graph_release import locks
from scripts.orion_stability import model as oscillator
from scripts.peak_preservation import fit as preservation
from scripts.shape_response import revision

from . import coverage

VERSION = "public-graph-panel-1"


def identity():
    return {
        "version": VERSION,
        "base": issue.identity(),
        "projection": pipeline.identity(),
        "feedback": oscillator.identity(),
        "repair": preservation.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in [Path(__file__), Path(coverage.__file__), Path(score.__file__)]
        },
    }


def choose(base, graph, feedback, revision):
    """Fix the numerical order before seeing any forecast request."""
    order = list(base["order"])
    if not order or order[-1] != "persistence":
        raise ValueError("Missing complete prior order")
    first = order[0]
    if first in score.GRAPH:
        if revision and revision.get("choice"):
            order.insert(0, "protected_response")
    else:
        family = graph["projection"]["contract"]
        if family and graph["status"] == "graph":
            order.insert(0, family["family"])
        if feedback.get("model"):
            if not family or family["family"] != "feedback":
                raise ValueError("Incompatible oscillator contract")
            order.insert(0, "oscillator")
    return order


def _oscillatory(root, projection, scope, rows):
    role = projection["contract"]
    reason = "outside_contract"
    if role and role["family"] == "feedback":
        target = role["target"]
        if scope["domains"].get(target) in (
            None,
            "unspecified",
            "unrestricted",
        ) and set(role["drivers"]) <= set(scope["permitted"][target]):
            try:
                return {"model": oscillator.fit(rows, checkpoint=root), "reason": None}
            except ValueError as exc:
                if str(exc) not in {
                    "Need sustained oscillation evidence at constant command",
                    "No qualified autonomous endpoint",
                    "Unexcited input or constant output",
                    "No resolved training effect for a required pathway",
                    "Training trajectory differs on fine grid",
                }:
                    raise
                reason = str(exc)
        else:
            reason = "incompatible_signed_dynamics"
    return {"model": None, "reason": reason}


def _sha(record):
    return record["artifact_sha256"] if record else None


def _summary(ctx, graph, stable, edit, rows):
    base = ctx["fit"]
    return {
        "previous": _sha(base),
        "graph": _sha(graph),
        "stable": content_hash(stable),
        "edit": _sha(edit),
        "roles": graph["projection"],
        "repair": None
        if edit is None
        else {k: edit.get(k) for k in ("status", "choice", "reason", "new_calls")},
        "oscillator": stable["reason"] or "available",
        "order": choose(base, graph, stable, edit),
        "coverage": coverage.extent([inputs(r) for r in rows]),
        "scales": score._scales(rows),
        "scientific_report": base["scientific_report"],
        "original_action": base["original_action"],
        "original_route": base["original_route"],
        "new_hypotheses": "unresolved",
    }


def train(root: Path, text: str, rows: list[dict]):
    """Fit from the task and public fitting rows with no saved-model argument."""
    rows = orion_training.public_rows(text, rows)
    request = {"public": content_hash([text, rows])}
    with _lock(root):
        code = identity()
        pin = locks.pin(root, request, code)
        if (root / "decision.json").exists():
            return restore(root)["decision"]
        parent = prepare.fit_one(root / "base", text, rows)
        fit.extend(root / "numerical", root / "base", parent["artifact_sha256"])
        ctx = issue.context(root / "numerical", root / "base")
        graph = pipeline.fit(root / "graph", text, rows)
        stable = locks.stage(
            root,
            "feedback",
            pin,
            lambda: _oscillatory(
                root / "oscillator",
                graph["projection"],
                ctx["fit"]["channel_scope"],
                rows,
            ),
        )
        edit = preservation.one(root / "response", ctx, rows)
        record = _summary(ctx, graph, stable, edit, rows)
        if identity() != code or request["public"] != content_hash([text, rows]):
            raise RuntimeError("Procedure or inputs changed during construction")
        return sealed_write(
            root / "decision.json",
            locks.plain({"plan": pin, "training_only": True, **request, **record}),
        )


def restore(root: Path):
    """Verify fitting inputs and every active graph before issuing any forecasts."""
    active = sealed_read(root / "decision.json")
    plan = sealed_read(root / "plan.json")
    text, rows, *_ = prepare.source(root / "base")
    digest = content_hash([text, rows])
    if (
        active["public"] != digest
        or not active["training_only"]
        or plan["config"] != {"public": digest}
        or active["plan"] != _sha(plan)
        or plan["code"] != identity()
        or plan["runtime"] != _runtime()
        or plan["source"] != _source_identity()
    ):
        raise ValueError("Different training packet, code or numerical environment")
    ctx = issue.context(root / "numerical", root / "base")
    graph = sealed_read(root / "graph/export.json")
    pipeline.check(graph)
    if graph["training"] != digest:
        raise ValueError("Different training subset for projected graph")
    saved = sealed_read(root / "feedback.json")
    if saved["plan"] != _sha(plan):
        raise ValueError("Wrong oscillator checkpoint")
    stable = saved["value"]
    if stable.get("model"):
        folder = root / "oscillator"
        trial = sealed_read(folder / "comparison.json")["value"]
        oscillator.verify_history(folder, trial)
        if (
            trial["training"] != content_hash(rows)
            or trial["models"]["stable"] != stable["model"]
        ):
            raise ValueError("Different fitted oscillator")
    edit = None
    if active["edit"]:
        folder = root / "response"
        first = sealed_read(folder / "initial/export.json")
        revision.check(first)
        edit = sealed_read(folder / "guard/export.json")
        preservation.verify(edit, first, rows)
        if first["source"]["model"] != content_hash(revision.affine.parent(ctx)):
            raise ValueError("Different response parent")
    details = _summary(ctx, graph, stable, edit, rows)
    if any(active[k] != v for k, v in details.items()):
        raise ValueError("Unverified choice or changed training record")
    return {
        "decision": active,
        "ctx": ctx,
        "graph": graph,
        "stable": stable["model"],
        "edit": edit,
    }
