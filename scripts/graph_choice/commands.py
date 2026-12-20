"""Optional shared whole-command comparison for public feedback hypotheses.

Fit and seal a single training decision. A forecast request cannot change the
choice, even if its input is outside the range of all training commands.
"""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import issue, prepare
from scripts.graph_extrapolation import plateau
from scripts.graph_release import locks
from scripts.orion_grouped.cold import KINDS as KEYS
from scripts.orion_nested import model as nested

from . import policy, selection

FOLDER = "command-review"


def identity():
    from . import refit

    return {
        "nested": content_hash(nested.identity()),
        # The cold-fit identity includes the graph policy and segment test.
        "fit": content_hash(refit.identity()),
        "selection": content_hash(Path(__file__).read_text()),
    }


def _parent(root):
    return policy.restore(root / "selection", root / "panel", root / "compact")


def eligible(bundle):
    """An unsupported public role, direction or domain must remain unsupported."""
    base, _, proposal = bundle
    d = base["decision"]
    role = d["roles"].get("contract")
    if not role or role["family"] != "feedback":
        return None
    if d["order"][0] == "oscillator" and base["stable"] and proposal["name"] == "cycle":
        return "whole"
    if plateau.gate(base) and d["order"][0] == "feedback" and not proposal["name"]:
        return "segments"
    return None


def rank(models, comparison):
    """Return one graph for all requests, penalizing incomplete inner evidence."""
    if set(models) != KEYS.keys():
        raise ValueError("Require both endpoint reports")
    risks = {
        k: None if "failure" in v else selection.risk(v)["risk"]
        for k, v in models.items()
    }
    supported = [v for v in risks if risks[v] is not None]
    baseline = min(supported, key=lambda k: (risks[k], k), default=None)
    if not comparison:
        return {"risk": baseline, "nested": None, "use": baseline, "risk_scores": risks}
    report = nested.select(comparison["groups"], risks)
    if (
        report != comparison["selection"]
        or risks != comparison["risks"]
        or report["risk"] != baseline
        or comparison["models"] != models
    ):
        raise ValueError("Nested selection changed")
    return {
        "risk": baseline,
        "nested": report["nested"],
        "risk_scores": risks,
        "use": report["nested"] or baseline,
        "scores": report["scores"],
        "flips": report["flips"],
        "groups": len(comparison["groups"]),
    }


def _decision(root, bundle, rows):
    from . import refit

    mode = eligible(bundle)
    if mode is None:
        return {"reason": "unchanged_public_policy", "use": None}
    endpoints = refit.endpoints(root, mode, bundle, rows)
    if not endpoints:
        return {"reason": "inadequate_constant_interval", "use": None}
    models = {k: r["model"] for k, r in endpoints.items()}
    comparison, reason = refit.compare(root / FOLDER, rows, endpoints)
    result = rank(models, comparison)
    if comparison:
        sealed_write(root / FOLDER / "comparison.json", {"detail": comparison})
    return {
        **result,
        "mode": mode,
        "models": models,
        "reason": reason,
        "comparison": comparison["artifact_sha256"] if comparison else None,
    }


def review(root: Path):
    """Extend only a verified training run. No inputs from later requests."""
    with _lock(root / FOLDER):
        bundle = _parent(root)
        parent = bundle[-1]
        prompt, rows, *_ = prepare.source(root / "panel/base")
        if content_hash([prompt, rows]) != parent["public"]:
            raise ValueError("Training set differs")
        source = identity()
        stamp = locks.pin(root / FOLDER, {"parent": parent["artifact_sha256"]}, source)
        result = _decision(root, bundle, rows)
        if identity() != source or _parent(root)[-1] != parent:
            raise ValueError("Training inputs, code or graph changed")
        return sealed_write(
            root / FOLDER / "decision.json",
            {
                "plan": stamp,
                "training_only": True,
                "scientific_assessment": "unresolved",
                "choice": result,
            },
        )


def read(root, bundle):
    """Check all graph identities before issuing from an existing training record."""
    saved = sealed_read(root / FOLDER / "decision.json")
    plan = sealed_read(root / FOLDER / "plan.json")
    parent = bundle[-1]
    if (
        plan["source"] != _source_identity()
        or plan["runtime"] != _runtime()
        or plan["code"] != identity()
        or plan["config"] != {"parent": parent["artifact_sha256"]}
        or saved["plan"] != plan["artifact_sha256"]
        or not saved["training_only"]
    ):
        raise ValueError("Invalid review plan")
    d = saved["choice"]
    if "models" in d:
        if d["mode"] not in ("whole", "segments") or d["mode"] != eligible(bundle):
            raise ValueError("Incompatible graph contract")
        comparison = None
        if d["comparison"]:
            comparison = sealed_read(root / FOLDER / "comparison.json")["detail"]
            if comparison["artifact_sha256"] != d["comparison"] or d[
                "comparison"
            ] != content_hash(
                {k: v for k, v in comparison.items() if k != "artifact_sha256"}
            ):
                raise ValueError("Changed inner selection")
        if any(d[k] != v for k, v in rank(d["models"], comparison).items()):
            raise ValueError("Changed selected family")
        if d["mode"] == "whole" and d["models"] != {
            "v3": bundle[0]["stable"],
            "v4": parent["model"],
        }:
            raise ValueError("Selected model differs from full training fit")
        if d["mode"] == "segments":
            from scripts.orion_grouped import cold

            _, rows, *_ = prepare.source(root / "panel/base")
            for k, m in d["models"].items():
                if cold.read(root / FOLDER / "outer" / k, rows, k)["model"] != m:
                    raise ValueError("Segment model changed")
    elif d["use"] is not None:
        raise ValueError("Unexpected replacement")
    return saved


def apply(record, d, request, domains):
    """Retain every numerical attempt and the independently sealed prior choice."""
    v = d["use"]
    old = record["methods"]["selected"]
    record["methods"]["before_commands"] = old
    if v is None:
        return record
    for name in [v, *[w for w in KEYS if w != v]]:
        kind = KEYS[name]
        if kind in record["attempts"]:
            continue
        m = d["models"][name]
        if "failure" not in m:

            def simulate(model=m, k=name):
                return nested.issue(model, request, k), {}

            record["attempts"][kind] = issue._attempt(simulate, request, domains)
    candidates = [KEYS[v], KEYS[d["risk"]], *KEYS.values(), old]
    used = next(
        k
        for k in candidates
        if record["attempts"].get(k, {}).get("status") == "forecast"
    )
    record["methods"]["selected"] = used
    record["command_fallback"] = used != KEYS[v]
    return record


def predict(root: Path, requests: list[dict]):
    if not isinstance(requests, list) or not requests:
        raise ValueError("Provide a nonempty list of input-only requests")
    bundle = _parent(root)
    review = read(root, bundle)
    d = review["choice"]
    domains = bundle[0]["ctx"]["fit"]["channel_scope"]["domains"]
    forecasts = [apply(policy.one(bundle, r), d, r, domains) for r in requests]
    return locks.plain(
        {
            "base_assessment": bundle[0]["decision"]["scientific_report"],
            "new_hypotheses": "unresolved",
            "choice": review["artifact_sha256"],
            "earlier_choice": bundle[-1]["artifact_sha256"],
            "command_comparison": {k: v for k, v in d.items() if k != "models"},
            "forecasts": forecasts,
        }
    )
