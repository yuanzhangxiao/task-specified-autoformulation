"""A reusable task interface for the pooled construction and selection procedure."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.closed_response import dynamics, search
from scripts.forecast_all import issue, prepare
from scripts.graph_panel import build, forecast
from scripts.graph_release import locks
from scripts.orion_cycles import model as cycle

from . import selection


def identity():
    return {
        "version": "whole-graph-choice-1",
        "base": forecast.identity(),
        "compact": search.identity(),
        "cycle": cycle.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (Path(__file__), Path(selection.__file__))
        },
    }


def _compact(root, public):
    plan = sealed_read(root / "plan.json")
    proposal = sealed_read(root / "decision.json")
    if (
        proposal["public"] != public
        or plan["config"] != {"public": public}
        or plan["code"] != search.identity()
        or plan["source"] != _source_identity()
        or plan["runtime"] != _runtime()
        or not proposal["training_only"]
        or proposal["plan"] != plan["artifact_sha256"]
    ):
        raise ValueError("Compact proposal does not belong to this fitting run")
    if (
        proposal["choices"]
        and search.decision(proposal["trials"]) != proposal["choices"]
    ):
        raise ValueError("Compact search selection differs")
    return proposal


def _bind(parent, compact):
    base = build.restore(parent)
    decision = base["decision"]
    proposal = _compact(compact, decision["public"])
    return (
        base,
        proposal,
        {
            "public": decision["public"],
            "parent": decision["artifact_sha256"],
            "compact": proposal["artifact_sha256"],
        },
    )


def _select(root, base, option, rows):
    name = None
    alternative = None
    review = {
        "accept": False,
        "strict": False,
        "reasons": ["no_executable_alternative"],
    }
    if base["stable"] and base["decision"]["order"][0] == "oscillator":
        # No second implementation of a role reader. The already admitted
        # oscillator meets the same signed numerical preconditions.
        run = cycle.comparison(rows, checkpoint=root / "cycle")
        proposal = run["models"]["stable"]
        if "failure" not in proposal:
            name, alternative = "cycle", proposal
            review = selection.cycle(base["stable"], alternative)
        else:
            review["reasons"] = [proposal["failure"]]
    elif option["choices"].get("protected"):
        name = "compact"
        j = option["choices"]["protected"]
        alternative = option["trials"][j]["model"]
        review = selection.compact(base, option, rows)
    return {"name": name, "model": alternative, "review": review}


def join(root: Path, parent: Path, compact: Path) -> dict:
    """Reuse the exact fitting subsets. No request data are arguments here."""
    base, option, ids = _bind(parent, compact)
    _, rows, *_ = prepare.source(parent / "base")
    with _lock(root):
        code = identity()
        key = locks.pin(root, ids, code)
        v = locks.stage(
            root, "decision", key, lambda: _select(root, base, option, rows)
        )
        if code != identity():
            raise ValueError("Source changed")
        return sealed_write(
            root / "choice.json",
            {
                "plan": key,
                **ids,
                **v,
                "scientific_assessment": "unresolved"
                if v["review"]["accept"]
                else "unchanged",
                "training_only": True,
            },
        )


def restore(root: Path, parent: Path, compact: Path):
    base, proposal, ids = _bind(parent, compact)
    plan = sealed_read(root / "plan.json")
    saved = sealed_read(root / "choice.json")
    detail = sealed_read(root / "decision.json")
    if (
        plan["config"] != ids
        or not ids.items() <= saved.items()
        or plan["artifact_sha256"] != saved["plan"]
        or detail["plan"] != saved["plan"]
        or any(saved[k] != v for k, v in detail["value"].items())
        or not saved["training_only"]
        or plan["code"] != identity()
        or plan["source"] != _source_identity()
        or plan["runtime"] != _runtime()
    ):
        raise ValueError("Mismatched source, subset or selected graph")
    if saved["name"] == "cycle":
        history = sealed_read(root / "cycle/comparison.json")["value"]
        cycle.verify_history(root / "cycle", history)
        if saved["model"] != history["models"]["stable"]:
            raise ValueError("Changed alternative feedback model")
    if saved["name"] == "compact":
        k = proposal["choices"]["protected"]
        if saved["model"] != proposal["trials"][k]["model"]:
            raise ValueError("Changed pulse model")
    return base, proposal, saved


def train(root: Path, text: str, rows: list[dict]):
    """Single task, no prior checkpoint required."""
    rows = sorted(rows, key=lambda r: r["trajectory_id"])
    build.train(root / "panel", text, rows)
    search.fit(root / "compact", text, rows)
    return join(root / "selection", root / "panel", root / "compact")


def route(previous, decision, challenger):
    """One fixed order across all requests, fallback only on numerical failure."""
    old = previous["method"]
    methods = {
        "prior": previous["previous"],
        "panel": old,
        "selected": old,
        "strict": old,
        "challenger": old,
    }
    attempts = previous["attempts"].copy()
    failed = None
    key = decision["name"]
    if key:
        if key in attempts or challenger is None:
            raise ValueError("Missing or duplicated option")
        attempts[key] = challenger
        if challenger["status"] == "forecast":
            methods["challenger"] = key
            if decision["review"]["accept"]:
                methods["selected"] = key
            if decision["review"]["strict"]:
                methods["strict"] = key
        else:
            failed = key
    return {
        "attempts": attempts,
        "methods": methods,
        "failed": failed,
        "parent_fallback": previous["fallback_after_failure"],
        "design": previous["design"],
    }


def one(bundle, request):
    base, compact, d = bundle
    result = forecast.one(base, request)  # validates all channel names and starts
    c = compact["contract"]
    scope = base["ctx"]["fit"]["channel_scope"]
    extra = None
    if d["name"] == "cycle":
        extra = issue._attempt(
            lambda: (cycle.predict(d["model"], request), {}), request, scope["domains"]
        )
    elif d["name"] == "compact":
        extra = issue._attempt(
            lambda: (dynamics.simulate(d["model"], [request])[0], {}),
            request,
            scope["domains"],
        )
    out = route(result, d, extra)
    out["unsupported_input_changes"] = [
        x["name"]
        for x in c.get("extra", [])
        if x["name"] in c["unvaried"]
        and any(t != x["origin"] for t in request["inputs"][x["name"]])
    ]
    out["support"] = result["original_support"]
    return out


def predict(root: Path, requests: list[dict]):
    if not isinstance(requests, list) or not requests:
        raise ValueError("Provide a list of input histories and initial values")
    bundle = restore(root / "selection", root / "panel", root / "compact")
    base, _, choice = bundle
    return locks.plain(
        {
            "choice": choice["artifact_sha256"],
            "base_assessment": base["decision"]["scientific_report"],
            "new_hypotheses": "unresolved",
            "forecasts": [one(bundle, x) for x in requests],
        }
    )
