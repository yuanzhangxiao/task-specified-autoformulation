"""Single public-task option for constrained calibration of a selected graph."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import prepare
from scripts.graph_choice import policy
from scripts.graph_release import locks
from scripts.orion_grouped import cold

from . import revision

FOLDER = "input-review"


def identity() -> dict:
    return {
        "gain_fit": revision.identity(),
        "driver": content_hash(Path(__file__).read_text()),
    }


def parent(root: Path) -> tuple:
    return policy.restore(root / "selection", root / "panel", root / "compact")


def record(root: Path, bundle: tuple, *, train: bool) -> tuple[dict, dict | None]:
    _, option, selected = bundle
    work = root / FOLDER
    code = identity()
    config = {"decision": selected["artifact_sha256"], "public": selected["public"]}
    pin = locks.pin if train else cold.check_plan
    key = pin(work, config, code)
    reason = "earlier_graph_selected"
    fitted = None
    choice = None
    if selected["name"] == "compact" and selected["review"]["accept"]:
        text, rows, *_ = prepare.source(root / "panel/base")
        if content_hash([text, rows]) != selected["public"]:
            raise ValueError("Changed fitting events")
        path = work / "constrained"
        if train:
            fitted = revision.refine(path, option, selected, rows, protect=True)
        else:
            saved = sealed_read(work / "decision.json")
            fitted = revision.load(path, saved["fit"])
        fixed = sealed_read(path / "plan.json")["config"]
        if fixed != {
            "parent": content_hash(selected),
            "option": content_hash(option),
            "rows": content_hash(rows),
            "protected_training": True,
        }:
            raise ValueError("Changed gain-fit inputs")
        choice = fitted["choice"]
        reason = "no_qualifying_contrast"
        if fitted["attempts"]:
            reason = "protected_improvement" if choice else "earlier_dynamics_retained"
    if identity() != code:
        raise ValueError("Changing gain review")
    return {
        "plan": key,
        "training_only": True,
        "scientific_assessment": "unresolved",
        "choice": {"use": choice, "reason": reason},
        "fit": fitted["artifact_sha256"] if fitted else None,
    }, fitted


def review(root: Path) -> dict:
    """Check every eligible input during fitting. No request guides the choice."""
    with _lock(root / FOLDER):
        bundle = parent(root)
        result, _ = record(root, bundle, train=True)
        if parent(root)[-1] != bundle[-1]:
            raise ValueError("Different base choice")
        return sealed_write(root / FOLDER / "decision.json", result)


def one(bundle: tuple, fitted: dict | None, request: dict) -> dict:
    """Retain every parent attempt and its fallback ordering."""
    item = policy.one(bundle, request)
    item["methods"]["before_input_review"] = item["methods"]["selected"]
    item["gain_fallback"] = False
    if fitted is None or not fitted["choice"]:
        return item
    new = revision.issue_one(fitted, request)
    if (
        new["design"] != item["design"]
        or new["attempts"]["parent"] != item["attempts"]["compact"]
    ):
        raise ValueError("Different forecast of the same parent")
    key = "protected_gain"
    item["attempts"][key] = new["attempts"][fitted["choice"]]
    if new["fallback"]:
        item["gain_fallback"] = True
    else:
        item["methods"]["selected"] = key
    return item


def predict(root: Path, requests: list[dict]) -> dict:
    if not isinstance(requests, list) or not requests:
        raise ValueError("Provide input-only requests")
    bundle = parent(root)
    saved = sealed_read(root / FOLDER / "decision.json")
    result, fitted = record(root, bundle, train=False)
    if result != {k: v for k, v in saved.items() if k != "artifact_sha256"}:
        raise ValueError("Different gain review")
    return locks.plain(
        {
            "base_assessment": bundle[0]["decision"]["scientific_report"],
            "new_hypotheses": "unresolved",
            "choice": saved["artifact_sha256"],
            "earlier_choice": bundle[-1]["artifact_sha256"],
            "input_review": saved["choice"],
            "forecasts": [one(bundle, fitted, request) for request in requests],
        }
    )
