"""Matched, training-only evidence for a requested adaptation response."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict

from scripts.feedback_paths.public import Brief

from . import design
from .signals import MODES, measure, objections, project

__all__ = ["assess", "contrasts", "project"]


def _pair(
    step: design.Step,
    off: int,
    events: list[design.Event],
    name: str,
    fitted: list[dict] | None,
) -> dict:
    a, b = events[step.on], events[off]
    observed = measure(step, a.time, a.targets[name], b.targets[name], None)
    problems = objections(observed)
    result = {
        **asdict(step),
        "off": off,
        "observed": observed,
        "supported": not problems,
        "observed_issues": problems,
        "onset_time": float(a.time[step.start]),
        "plateau_time": float(a.time[step.plateau]),
        "end_time": float(a.time[step.end]),
    }
    if fitted is None:
        return result
    y, ref = fitted[step.on][name], fitted[off][name]
    predicted = measure(step, a.time, y, ref, observed)
    mismatch = objections(predicted, None if problems else observed)
    status = "unresolved" if problems else ("conflict" if mismatch else "consistent")
    return result | {
        "predicted": predicted,
        "predicted_issues": mismatch,
        "status": status,
    }


def _collect(
    brief: Brief, rows: list[dict], source: str, target: str, curves: list[dict] | None
) -> tuple[list, list, list, list]:
    if source not in brief.u or target not in brief.y:
        raise ValueError("Use a supplied source and a target role alias")
    src, name = brief.keys[source], brief.keys[target]
    events = [design.event(brief, r) for r in rows]
    predictions = None
    if curves is not None:
        if len(curves) != len(events):
            raise ValueError("Expected one curve per fitting event")
        predictions = [
            design.forecast(e, c) for e, c in zip(events, curves, strict=True)
        ]
    if brief.task.initialization != "common_hidden_preparation":
        return [], [], [], ["shared_preparation_not_declared"]
    if src in brief.task.names("fixed_covariates"):
        return [], [], [], ["non_dynamic_source"]
    pairs, unmatched, excluded = [], [], []
    for i, a in enumerate(events):
        step, why = design.first_move(i, a, src)
        if step is None:
            excluded.append({"on": i, "reason": why})
            continue
        controls = [
            j
            for j, b in enumerate(events)
            if j != i and design.matches(a, b, src, step.end)
        ]
        if not controls:
            unmatched.append(asdict(step))
        for j in controls:
            pairs.append(_pair(step, j, events, name, predictions))
    errors = []
    if unmatched:
        errors.append("no_exact_control")
    if not pairs and not unmatched:
        errors.append("no_sustained_step")
    return pairs, unmatched, excluded, errors


def contrasts(brief: Brief, rows: list[dict], source: str, target: str) -> list[dict]:
    """Freeze the two observed landmarks per mode before looking at predictions."""
    pairs, _, _, _ = _collect(brief, rows, source, target, None)
    supported = [r for r in pairs if r["supported"]]
    multiplicity = Counter(p["on"] for p in supported)
    return [
        {
            "source": source,
            "target": target,
            **{k: r[k] for k in ("on", "off", "start", "plateau", "end", "step")},
            **{k: r["observed"][k] for k in MODES},
            "weight": 1.0 / multiplicity[r["on"]],
        }
        for r in supported
    ]


def _view(pairs: list[dict], mode: str) -> dict[str, int]:
    """Separate observed returns from reproduction on the jointly supported set."""
    supported = [p for p in pairs if p["supported"]]
    return {
        "observed_return": sum(p["observed"][mode]["returns"] for p in pairs),
        "jointly_supported": len(supported),
        "reproduced": sum(
            p["predicted"]["common_prefix"]
            and p["predicted"][mode]["returns"]
            and p["predicted"][mode]["direction"] == p["observed"][mode]["direction"]
            for p in supported
        ),
    }


def assess(
    brief: Brief,
    rows: list[dict],
    curves: list[dict],
    source: str,
    target: str,
) -> dict:
    """Check both views on all informative matched steps. No fitting or ranking."""
    if curves is None:
        raise ValueError("Expected fitted curves")
    pairs, unmatched, excluded, reasons = _collect(brief, rows, source, target, curves)
    status_counts = Counter(p["status"] for p in pairs)
    matched = len({p["on"] for p in pairs})
    counts = {
        "rows": len(rows),
        "steps": matched + len(unmatched),
        "matched_steps": matched,
        "unmatched": len(unmatched),
        "pairs": len(pairs),
        "supported": sum(p["supported"] for p in pairs),
        **{s: status_counts[s] for s in ("consistent", "conflict", "unresolved")},
    }
    for p in pairs:
        if not p["supported"]:
            reasons.extend(f"observed_{k}" for k in p["observed_issues"])
        elif p["predicted_issues"]:
            reasons.extend(f"predicted_{k}" for k in p["predicted_issues"])
    if counts["conflict"]:
        status = "conflict"
    elif not pairs or unmatched or counts["unresolved"]:
        status = "unresolved"
    else:
        status = "consistent"
    return {
        "source": source,
        "target": target,
        "status": status,
        "counts": counts,
        "views": {mode: _view(pairs, mode) for mode in MODES},
        "reasons": sorted(set(reasons)),
        "pairs": pairs,
        "unmatched": unmatched,
        "excluded": excluded,
    }
