"""Forecast what is common to a family with an unresolved input coefficient."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import unexcited_paths as paths
from scripts.closed_response import audit, dynamics, search
from scripts.forecast_all import issue, prepare
from scripts.graph_panel import panel
from scripts.graph_release import locks
from scripts.orion_grouped import cold

from . import bindings, commands, policy, role_options, selection


def identity() -> dict:
    return {
        "roles": bindings.identity(),
        "method": content_hash(Path(__file__).read_text()),
        "paths": content_hash(Path(paths.__file__).read_text()),
    }


def family(option: dict, rows: list[dict], base: dict) -> dict:
    """Require at least two different, structurally admissible gains on one edge."""
    c = option["contract"]
    key = option["choices"]["protected"]
    if not key or len(c["unvaried"]) != 1:
        return {"reason": "unsupported_dimension_or_fit"}
    name = c["unvaried"][0]
    trial = option["trials"][key]
    check = audit.check(c, trial["model"])
    if check != trial["audit"]:
        raise ValueError("Changed pathway audit")
    if not check["eligible"] or trial["metrics"]["domains"]:
        return {"reason": "rejected_parent"}
    g = trial["model"]["graph"]
    ports = [
        p for x, p in zip(g["external"], g["ports"], strict=True) if x["name"] == name
    ]
    if ports != [[]] or paths.constant(g, rows).keys() != {name}:
        return {"reason": "requires_one_zero_port"}
    review = selection.compact(base, option, rows)
    if not review["strict"]:
        return {"reason": "training_protection", "review": review}
    choices = paths.alternative_set(option, rows)
    ports = {}
    for v in choices["alternatives"]:
        ports.setdefault(v["target"], set()).add(v["gain"])
    if not any(len(p) >= 2 for p in ports.values()):
        return {"reason": "no_shared_family"}
    return {
        "reason": "conditional_common_response",
        "review": review,
        "family": choices,
        "no_gain_identified": True,
    }


def previous(source: Path):
    bundle = commands._parent(source)
    prior = sealed_read(source / bindings.FOLDER / "decision.json")
    value, _ = bindings._record(source, bundle, train=False)
    if value != {k: v for k, v in prior.items() if k != "artifact_sha256"}:
        raise ValueError("Changed binding decision")
    return bundle, prior


def resolve(root: Path, source: Path, bundle: tuple, prior: dict) -> dict:
    decision = prior["choice"]
    if decision["reason"] != "no_variation_for_every_binding":
        return {"reason": "unchanged_previous_choice"}
    text, rows, *_ = prepare.source(source / "panel/base")
    if content_hash([text, rows]) != bundle[-1]["public"]:
        raise ValueError("Changed original fitting data")
    packet = role_options.proposal(text, rows)
    if not packet or packet["obligations"] != decision["required_by_union"]:
        raise ValueError("Different requirements")
    search.fit(root / "compact", packet["projected"], rows)
    option = policy._compact(
        root / "compact", content_hash([packet["projected"], rows])
    )
    if option["contract"] != packet["contract"]:
        raise ValueError("Different contract")
    return family(option, rows, bundle[0])


def review(root: Path, source: Path) -> dict:
    """Use only an earlier binding fit and its training packet."""
    panel.valid(root, [source])
    with _lock(root):
        code = identity()
        bundle, prior = previous(source)
        key = locks.pin(root, {"prior": prior["artifact_sha256"]}, code)
        result = locks.stage(
            root, "conditional", key, lambda: resolve(root, source, bundle, prior)
        )
        if code != identity() or previous(source)[1] != prior:
            raise ValueError("Changing review")
        return sealed_write(
            root / "decision.json",
            {
                "training_only": True,
                "prior": prior["artifact_sha256"],
                "plan": key,
                "summary": content_hash(result),
                "scientific_assessment": "unresolved",
                "reason": result["reason"],
            },
        )


def apply(group: dict, item: dict, request: dict) -> None:
    """A changed input has no identified gain. Retain the earlier numerical output."""
    fixed = group["constants"]
    if len(fixed) != 1 or item["design"] != content_hash(request):
        raise ValueError("Unsupported conditional request")
    driver, origin = next(iter(fixed.items()))
    values = request["inputs"][driver]
    if not values or len(values) != len(request["time"]):
        raise ValueError("Expected complete forcing history")
    meta = {
        "source": driver,
        "reference": origin,
        "candidates": len(group["alternatives"]),
        "gain_identified": False,
        "mechanism": "unresolved",
    }
    item["methods"]["before_conditioning"] = item["methods"]["selected"]
    item["conditional"] = meta
    if any(x != origin for x in values):
        meta["status"] = "unidentified_change"
        item["unsupported_input_changes"] = sorted(
            {*item.get("unsupported_input_changes", []), driver}
        )
        return
    trial = issue._attempt(
        lambda: (dynamics.simulate(group["reference"], [request])[0], {}),
        request,
        group["contract"]["domains"],
    )
    item["attempts"]["common_prediction"] = trial
    if trial["status"] == "forecast" and not trial["warnings"]:
        meta["status"] = "invariant"
        item["methods"]["selected"] = "common_prediction"
    else:
        meta["status"] = "numerical_fallback"


def predict(root: Path, source: Path, requests: list[dict]) -> dict:
    """Issue every request without fitting or reading its outcomes."""
    prior = bindings.predict(source, requests)
    fixed = cold.check_plan(root, {"prior": prior["choice"]}, identity())
    saved = sealed_read(root / "decision.json")
    proof = sealed_read(root / "conditional.json")
    record = proof["value"]
    if (
        saved["prior"] != prior["choice"]
        or saved["plan"] != fixed
        or proof["plan"] != fixed
        or saved["summary"] != content_hash(record)
        or not saved["training_only"]
        or saved["reason"] != record["reason"]
    ):
        raise ValueError("Changed conditional decision")
    if "family" in record:
        for item, request in zip(prior["forecasts"], requests, strict=True):
            apply(record["family"], item, request)
    return locks.plain(
        prior
        | {
            "conditional_choice": saved["artifact_sha256"],
            "scope": saved["reason"],
            "new_hypotheses": "unresolved",
        }
    )
