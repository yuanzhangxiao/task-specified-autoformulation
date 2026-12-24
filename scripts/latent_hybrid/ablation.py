"""Training-only, fixed-coefficient checks of newly nominated memories."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric, review
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks, release
from scripts.orion_unified import api
from scripts.protected_rehearsal import predict, shapes

from . import chain, probe, traces


def aligned(law, item: dict, events: list[dict]):
    """Change only this filter's initial value using the observed driver start."""
    driver, hidden = item["driver"], item["hidden"]
    if driver not in law.targets or driver == hidden or not item["scale"]:
        raise ValueError("No independent measured driver")
    j = law.levels.index(hidden)
    schedules = []
    for s, e in zip(law.schedules, events, strict=True):
        start = s.start.copy()
        value = e["initial"][driver]
        if not np.isfinite(value):
            raise ValueError("Nonfinite measured driver")
        start[j] = (value - item["origin"]) / item["scale"]
        schedules.append(replace(s, start=start))
    return replace(law, schedules=schedules)


def assess(saved: dict, option: dict, packet: Path) -> dict | None:
    """Analyze only dynamic drivers with a certified affine transformation."""
    text, rows = release.packet(packet)
    rec, rule = saved["record"], saved["rule"]
    if content_hash([text, rows]) != rec["origin"]["public"]:
        raise ValueError("Mismatched public packet")
    events = [inputs(r) for r in rows]
    item = traces.revised_transfer(saved, option, events)
    if not item:
        return None
    study = shapes.Study.make(rec, rows, api.predict(rec, events))
    team, _ = predict.bind(rec, rule, saved["proof"], events)
    study = replace(study, team=team)
    model, parts = rule["model"], rule["parts"]
    law = numeric.bundle(team, model)
    base = probe.measure(study, law, model, parts)
    if base["nmse"] is None or not np.isclose(
        base["nmse"], saved["metrics"]["nmse"], rtol=1e-10, atol=1e-12
    ):
        raise ArithmeticError("Could not reproduce revised training forecast")
    result = {"base": base}
    for k in ("instant", "hold", "aligned"):
        changed = (
            aligned(law, item, events)
            if k == "aligned"
            else probe.intervene(law, item, k)
        )
        result[k] = probe.measure(study, changed, model, parts)
    # Retain event-level errors to distinguish a start effect from a persistent lag.
    for label, system in (("base", law), ("aligned", aligned(law, item, events))):
        if result[label]["nmse"] is None:
            continue
        curves = numeric.Engine(system, parts)()
        by_event = review.split(rows, law.targets, curves.y)
        result[label]["events"] = study.scores(by_event)["events"]
    return {"filter": item, "scores": result}


def audit(root: Path, case: str, panel: dict, options: dict) -> dict:
    """Only the signed route, never a human designation, triggers a replay."""
    folder = root / "visuals" / case / "substitutions"
    code = [ids.sha(Path(f)) for f in (__file__, probe.__file__, traces.__file__)]
    result = {}
    with _lock(folder):
        for name, spec in panel.items():
            if not spec or not spec["active"]:
                continue
            saved = chain.check(
                root / "chain" / case, spec["checkpoint"], spec["receipt"]
            )
            offer = options[name]["offer"]
            key = content_hash([spec, offer, code])

            def verify(saved=saved, offer=offer):
                return {"result": assess(saved, offer, design.ROOT / "compiled" / case)}

            result[name] = locks.stage(folder, key, key, verify)["result"]
    return result
