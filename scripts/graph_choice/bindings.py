"""Optional training-only recovery. Keep the uncertainty about the user's words."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.closed_response import audit, search
from scripts.forecast_all import graph, prepare
from scripts.graph_release import locks
from scripts.orion_grouped import cold

from . import commands, policy, role_options, selection

FOLDER = "binding-review"


def identity() -> dict:
    return {
        "parent": policy.identity(),
        "policy_helpers": content_hash(Path(commands.__file__).read_text()),
        "receipt_check": content_hash(Path(cold.__file__).read_text()),
        "rules": content_hash(Path(role_options.__file__).read_text()),
        "review": content_hash(Path(__file__).read_text()),
    }


def eligible(bundle) -> bool:
    """Only reconsider references issued after an incomplete interpretation."""
    base, original, choice = bundle
    return bool(
        choice["name"] is None
        and not original["choices"]
        and original["contract"]["status"] == "unsupported_specification"
        and base["ctx"]["fit"]["channel_scope"]["basis"] == "channel_roles_only"
        and base["decision"]["order"] == ["response_reference", "persistence"]
    )


def common_trials(contract: dict, trials: dict) -> dict:
    """Require every path even when a missing edge would otherwise be excused."""
    accepted = {}
    for tag, trial in trials.items():
        if "model" not in trial:
            continue
        check = audit.check(contract, trial["model"])
        if check != trial["audit"]:
            raise ValueError("Changed graph audit")
        if (
            check["eligible"]
            and not check["missing"]
            and not trial["metrics"]["domains"]
        ):
            accepted[tag] = trial
    return accepted


def _decision(root: Path, bundle: tuple, *, train: bool) -> tuple:
    base, _, parent = bundle
    prior = {"use": None, "reason": "unchanged_public_policy"}
    if not eligible(bundle):
        return prior, bundle
    prompt, rows, *_ = prepare.source(root / "panel/base")
    if content_hash([prompt, rows]) != parent["public"]:
        raise ValueError("Different training set")
    v = role_options.proposal(prompt, rows)
    if not v:
        return {**prior, "reason": "unsupported_clause"}, bundle
    contract = v["contract"]
    detail = {
        **prior,
        "binding": v["binding"],
        "required_by_union": v["obligations"],
        "domains": v["domains"],
        "unvaried": contract["unvaried"],
    }
    for target, kind in base["ctx"]["fit"]["channel_scope"]["domains"].items():
        if kind != "unspecified" and contract["domains"].get(target) != kind:
            return {**detail, "reason": "inconsistent_domains"}, bundle
    if contract["unvaried"]:
        return {**detail, "reason": "no_variation_for_every_binding"}, bundle
    stage = root / FOLDER / "compact"
    if train:
        search.fit(stage, v["projected"], rows)
    option = policy._compact(stage, content_hash([v["projected"], rows]))
    if option["contract"] != contract:
        raise ValueError("Graph contract differs from the combined interpretations")
    trials = common_trials(contract, option["trials"])
    choices = search.decision(trials)
    key = choices["protected"]
    detail.update(
        {
            "candidate": option["artifact_sha256"],
            "total": len(option["trials"]),
            "common": len(trials),
            "preferred": key,
        }
    )
    if not key:
        return {**detail, "reason": "no_common_graph"}, bundle
    common = option | {"trials": trials, "choices": choices}
    review = selection.compact(base, common, rows)
    if not review["accept"]:
        return {**detail, "reason": "training_protection", "review": review}, bundle
    choice = {"name": "compact", "review": review, "model": trials[key]["model"]}
    return {
        **detail,
        "reason": "graph_covers_all_bindings",
        "use": "compact",
        "review": review,
    }, (base, common, choice)


def _record(root: Path, bundle: tuple, *, train: bool) -> tuple:
    check = locks.pin if train else cold.check_plan
    code = identity()
    bind = {"parent": bundle[-1]["artifact_sha256"], "public": bundle[-1]["public"]}
    key = check(root / FOLDER, bind, code)
    d, updated = _decision(root, bundle, train=train)
    if code != identity():
        raise ValueError("Binding review changed")
    return {
        "plan": key,
        "choice": d,
        "training_only": True,
        "scientific_assessment": "unresolved",
    }, updated


def review(root: Path) -> dict:
    """Record every interpretation and the conservative replacement decision."""
    with _lock(root / FOLDER):
        bundle = commands._parent(root)
        result, _ = _record(root, bundle, train=True)
        if commands._parent(root)[-1] != bundle[-1]:
            raise ValueError("Changed earlier choice")
        return sealed_write(root / FOLDER / "decision.json", result)


def predict(root: Path, requests: list[dict]) -> dict:
    if not isinstance(requests, list) or not requests:
        raise ValueError("Expected a nonempty list of input-only requests")
    bundle = commands._parent(root)
    saved = sealed_read(root / FOLDER / "decision.json")
    record, updated = _record(root, bundle, train=False)
    if record != {k: v for k, v in saved.items() if k != "artifact_sha256"}:
        raise ValueError("Changed role selection")
    events = []
    d = record["choice"]
    for req in requests:
        result = policy.one(updated, req)
        for item in result["attempts"].values():
            if item["status"] == "forecast" and d.get("domains"):
                extra = graph.domain_issues([item["predicted"]], d["domains"])
                item["warnings"] = sorted(set(item.get("warnings", [])) | set(extra))
        events.append(result)
    return locks.plain(
        {
            "base_assessment": bundle[0]["decision"]["scientific_report"],
            "new_hypotheses": "unresolved",
            "choice": saved["artifact_sha256"],
            "earlier_choice": bundle[-1]["artifact_sha256"],
            "binding_review": d,
            "forecasts": events,
        }
    )
