"""Replay and re-estimate response candidates without changing the acceptance rule."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import issue
from scripts.graph_release import locks, release
from scripts.shape_response import criteria, landmarks, menu, revision

from . import dominance, polish


def identity():
    return {
        "source": revision.identity(),
        "code": {
            p.name: content_hash(p.read_text())
            for p in [Path(__file__), Path(dominance.__file__), Path(polish.__file__)]
        },
    }


def _state(first, rows):
    d = first["driver"] | {"events": first["training_effects"]}
    scales = first["scales"]
    prior = criteria.stage(rows, first["curves_before"], scales, d, first["domains"])
    if criteria.report(prior) != first["prior"]:
        raise ValueError("Different prior response checks")
    return {
        "affine": first["affine"],
        "driver": d,
        "events": [inputs(r) for r in rows],
        "neutral": first["baseline"],
        "domains": first["domains"],
        "scales": scales,
        "prior": prior,
        "original": first["curves_before"],
    }


def fitting(root: Path, first, rows):
    revision.check(first)
    origin = content_hash(rows)
    if first["source"]["rows"] != origin:
        raise ValueError("Different fitting observations")
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"first": first["artifact_sha256"], "rows": origin}, code)
        info = {
            "status": first["status"],
            "reason": first.get("reason"),
            "choice": None,
        }
        if first["status"] in ("revised", "retained"):
            state = _state(first, rows)
            trials = first["trials"]
            if criteria.choose(trials) != first["alternatives"]["selected"]:
                raise ValueError("Original selection mismatch")
            extras = polish.refine(
                rows, state, trials, lambda k, f: locks.stage(root, k, pin, f)
            )
            combined = trials | extras
            choice = criteria.choose(combined)
            info = {
                "status": "revised" if choice else "retained",
                "reason": None,
                "affine": first["affine"],
                "driver": first["driver"],
                "domains": first["domains"],
                "trials": extras,
                "previous": first["alternatives"]["selected"],
                "choice": choice,
                "solution": combined.get(choice),
                "improved_eligibility": bool(
                    choice and not first["alternatives"]["selected"]
                ),
                "new_calls": sum(
                    e.get("fit", {}).get("calls", 0) for e in extras.values()
                ),
            }
        if identity() != code or content_hash(rows) != origin:
            raise ValueError("Inputs or program changed")
        return sealed_write(
            root / "export.json",
            locks.plain(
                {
                    **info,
                    "plan": pin,
                    "code": content_hash(code),
                    "first": first["artifact_sha256"],
                    "rows": origin,
                    "training_only": True,
                    "scientific_status": "unchanged_assessment",
                }
            ),
        )


def check(export):
    if not (
        release._verified(export)
        and export.get("code") == content_hash(identity())
        and export.get("scientific_status") == "unchanged_assessment"
        and export.get("training_only") is True
    ):
        raise ValueError("Invalid refinement")


def verify(export, first, rows):
    check(export)
    if export["first"] != first["artifact_sha256"] or export["rows"] != content_hash(
        rows
    ):
        raise ValueError("Source selection changed")
    if "trials" in export:
        combined = first["trials"] | export["trials"]
        chosen = criteria.choose(combined)
        if export["choice"] != chosen or export["solution"] != combined.get(chosen):
            raise ValueError("Selection mismatch")


def predict(export, requests, factor=4):
    check(export)
    if not requests or not export["choice"]:
        raise ValueError("No selected response or no requests")
    m, d = export["affine"], export["driver"]
    neutral = revision.affine.batch(m, requests, neutral=d)
    return menu.response(m, d, export["solution"], requests, neutral, factor=factor)


def attempts(export, requests):
    check(export)
    if not export["choice"]:
        return {}
    return {
        "selected": {
            label: issue._attempt(
                lambda e=e: (predict(export, [e])[0], {}), e, export["domains"]
            )
            for label, e in sorted(requests.items())
        }
    }


def one(root: Path, context, rows):
    """The trigger, initial search and continuation receive fitting data alone."""
    if not landmarks.support(rows):
        return None
    model = revision.affine.parent(context)
    first = revision.fit(root / "initial", model, rows)
    return fitting(root / "guard", first, rows)
