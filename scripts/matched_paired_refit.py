"""Run one unchanged fit and at most one nominated edit on a protected parent."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from autoformalism.research import equation_scopes, feedback_windows
from autoformalism.staged_topology import content_hash
from scripts import align_selective_edits as aligned

audit = aligned.audit
screen = aligned.screen
solver = audit.solver


def inputs(packet: dict, budget: int) -> dict | None:
    """Choose the largest unexposed output error and allow joint compensation.

    Use all free non-initializer coordinates in *both* arms. No nominations,
    selected blocks, or fitted coefficients from the later pilot are inputs.
    """
    ev = feedback_windows.assess(
        packet["report"],
        packet["curves"],
        packet["fit"]["scales"],
        train=packet["train"],
    )
    if ev["status"] != "selected":
        return None
    engine = solver.refit_feedback.engine_for(packet)
    free = [k for k, f in zip(engine.keys, engine.free, strict=True) if f]
    scope = equation_scopes.describe(packet["spec"], packet["fit"], free)
    if scope["status"] != "ready":
        return None
    keys = [k for k in free if k not in scope["initial"]]
    if not keys:
        return None
    limit = solver.anchors(engine, ev, packet["curves"], packet["curves"])[1]
    err = limit.errors(packet["curves"])
    es = screen.refit.sensitivity
    focus, events, metrics = es.levels(
        err, engine.names, limit.events, exclude=[ev["selection"]["on"]]
    )
    for key, j, a, b, _, phases in limit.regions:
        delta = err[j, a] - err[j, b]
        metrics.append(es.Objective(key + "/waveform", delta))
        metrics.extend(es.Objective(key + "/" + k, delta[v]) for k, v in phases.items())
    rows = [
        {"name": m.name, "target": m.target, "loss": float(m.gram()[0, 0])}
        for m in metrics
    ]
    loss = float(np.mean([r["loss"] for r in rows if r["target"]]))
    choice = {
        "focus": focus,
        "events": events,
        "metrics": rows,
        "chosen": {"keys": keys},
        "loss": loss,
        "threshold": max(2e-8, 1e-4 * loss),
    }
    return {
        "choice": choice,
        "original": packet,
        "packet": packet,
        "budget": budget,
        "evidence": ev,
    }


def _model(packet: dict, review: dict) -> dict:
    """Always export start zero after both starts agree."""
    return {
        "spec": packet["spec"],
        "fit": review["attempts"][0]["report"]["fit"],
        "seed": packet["seed"],
    }


def _improved(data: dict, review: dict) -> bool:
    if not review["step_verified"]:
        return False
    rows = audit._arm(data, review)
    return all(
        all(
            r[k]
            for k in (
                "replayed",
                "terminal_matches",
                "guards_ok",
                "mechanism_ok",
                "confirmed",
            )
        )
        for r in rows
    )


def run(packet: dict, budget: int, folder: Path, on_control: Callable) -> dict:
    """Fit one arm at a time. Both are charged for the common refit."""
    data = inputs(packet, budget)
    result = {
        "control": None,
        "revision": None,
        "control_calls": 0,
        "screen_calls": 0,
        "revision_calls": 0,
        "details": {},
    }
    if not data:
        on_control(None, 0)
        return result | {"status": "no_paired_target"}
    choice = data["choice"]
    details = result["details"]
    details.update(
        focus=choice["focus"],
        events=choice["events"],
        loss=choice["loss"],
        keys=choice["chosen"]["keys"],
    )
    pin = content_hash(data)
    args = (folder / "control", pin, packet, packet, data["evidence"], choice, budget)
    shots = [audit.extra._solve((*args, start)) for start in (0, 1)]
    control = aligned.study.review(args, shots)
    details["control"] = _summary(control)
    result["control_calls"] = sum(s["calls"] for s in shots)
    if _improved(data, control):
        result["control"] = _model(packet, control)
    on_control(result["control"], result["control_calls"])
    controls = aligned._controls(data, control)
    if not controls:
        return result | {"status": "unresolved_control"}
    menu = screen.neutral_edits.menu(packet, choice["focus"])
    scores = []
    for edit in menu:
        try:
            probe = screen.score(data, edit)
        except (
            ValueError,
            ArithmeticError,
            RuntimeError,
            TimeoutError,
            np.linalg.LinAlgError,
        ) as exc:
            probe = {"status": "unresolved", "reason": str(exc)[:180]}
        scores.append(
            {k: v for k, v in probe.items() if k not in ("edges", "parent", "child")}
            | {"id": edit["id"]}
        )
    pick = screen.conditional_edits.choose(scores)
    details.update(probes=scores, pick=pick)
    result["screen_calls"] = sum(r.get("calls", 0) for r in scores)
    if not pick["edit"]:
        return result | {"status": pick["status"]}
    edit = next(e for e in menu if e["id"] == pick["edit"])
    entry = {"pin": content_hash([pin, control, scores, edit]), "edit": edit}
    args = aligned.study.inputs(folder, "trial", entry, "challenger", data)
    shots = [aligned._solve(args, controls, i) for i in (0, 1)]
    trial = aligned.study.review(args, shots)
    result["revision_calls"] = sum(s["calls"] for s in shots)
    record = audit.compare(data, edit, {"control": control, "challenger": trial})
    details.update(trial=_summary(trial), comparison=record)
    if record["status"] == "challenger_supported":
        result["revision"] = _model(args[2], trial)
    return result | {"status": record["status"]}


def _summary(review: dict) -> dict:
    return {
        "agreement": review["agreement"],
        "attempts": [
            {
                "calls": a["shot"]["calls"],
                "stop": a["shot"]["stop"],
                "score": a.get("score"),
                "violations": a["violations"],
                "box_active": a["shot"]["unit_box_active"],
            }
            for a in review["attempts"]
        ],
    }
