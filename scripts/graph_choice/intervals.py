"""Optional constant-interval evidence with the ordinary training selector.

Extend the deterministic public policy only if no entire constant input
triggered the same dynamics. All applications retain the original curves.
"""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import prepare
from scripts.graph_extrapolation import plateau
from scripts.graph_release import locks
from scripts.orion_grouped import cold

from . import commands, policy

FOLDER = "interval-review"


def identity():
    return {
        "policy": commands.identity(),
        "intervals": content_hash(Path(__file__).read_text()),
    }


def _decision(root, bundle, *, train):
    """Reconstruct the decision from the recorded optimizer histories on read."""
    choice = bundle[-1]
    base = {"use": None, "reason": "unchanged_public_policy"}
    if commands.eligible(bundle) != "segments":
        return base
    prompt, rows, *_ = prepare.source(root / "panel/base")
    if content_hash([prompt, rows]) != choice["public"]:
        raise ValueError("Different training set")
    if plateau.provisional(prompt, rows) is None:
        return {**base, "reason": "inadequate_constant_interval"}
    reports = {}
    for k, family in commands.KEYS.items():
        folder = root / FOLDER / k
        if train:
            plateau.solve(folder, family, rows)
        reports[k] = cold.read(folder, rows, k)
    models = {k: v["model"] for k, v in reports.items()}
    ranking = commands.rank(models, None)
    use = ranking["use"]
    if commands.KEYS.get(use) != plateau.choose(
        {commands.KEYS[k]: v for k, v in models.items()}
    ):
        raise ValueError("Training policy mismatch")
    return {
        **ranking,
        "reason": "constant_interval" if use else "unqualified_interval_fits",
        "receipts": {k: v["receipt"] for k, v in reports.items()},
        "models": models,
    }


def _record(root, bundle, *, train):
    bind = {"parent": bundle[-1]["artifact_sha256"]}
    check = locks.pin if train else cold.check_plan
    code = identity()
    stamp = check(root / FOLDER, bind, code)
    d = _decision(root, bundle, train=train)
    if code != identity():
        raise ValueError("Interval comparison changed")
    return {
        "plan": stamp,
        "choice": d,
        "training_only": True,
        "scientific_assessment": "unresolved",
    }


def review(root: Path):
    """No inner model fits and no access to future requests."""
    with _lock(root / FOLDER):
        bundle = commands._parent(root)
        result = _record(root, bundle, train=True)
        if commands._parent(root)[-1] != bundle[-1]:
            raise ValueError("Changed earlier choice")
        return sealed_write(root / FOLDER / "decision.json", result)


def predict(root: Path, requests: list[dict]):
    if not isinstance(requests, list) or not requests:
        raise ValueError("Expected a nonempty list of input-only requests")
    bundle = commands._parent(root)
    review = sealed_read(root / FOLDER / "decision.json")
    if _record(root, bundle, train=False) != {
        k: v for k, v in review.items() if k != "artifact_sha256"
    }:
        raise ValueError("Changed interval selection")
    d = review["choice"]
    domains = bundle[0]["ctx"]["fit"]["channel_scope"]["domains"]
    events = []
    for req in requests:
        r = commands.apply(policy.one(bundle, req), d, req, domains)
        r["methods"]["before_intervals"] = r["methods"].pop("before_commands")
        r["interval_fallback"] = r.pop("command_fallback", False)
        events.append(r)
    return locks.plain(
        {
            "base_assessment": bundle[0]["decision"]["scientific_report"],
            "new_hypotheses": "unresolved",
            "choice": review["artifact_sha256"],
            "earlier_choice": bundle[-1]["artifact_sha256"],
            "interval_review": {k: v for k, v in d.items() if k != "models"},
            "forecasts": events,
        }
    )
