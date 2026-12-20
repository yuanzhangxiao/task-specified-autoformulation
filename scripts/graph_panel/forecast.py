"""Issue the chosen ODE before looking at any post-start target values."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import pipeline
from scripts.forecast_all import issue
from scripts.graph_release import locks
from scripts.orion_stability import model as oscillator
from scripts.peak_preservation import fit as preservation

from . import build, coverage


def identity():
    return {
        "build": build.identity(),
        "forecast": content_hash(Path(__file__).read_text()),
    }


def _comparison(trials, primary, reference, decision, event, domains):
    """Two secondary numerical probes. Neither can alter the selected source."""
    fractions = coverage.coverage(decision["coverage"], event)
    info = {
        "memory_fraction": float(min(fractions)),
        "outside_samples": int(np.sum(fractions < 1.0 - 1e-10)),
        "disagreement": None,
    }
    if reference is None:
        return info
    graph = trials[primary]["predicted"]
    ref = trials[reference]["predicted"]
    info["disagreement"] = coverage.between(graph, ref, decision["scales"])
    for label, coef in (("midpoint", 0.5), ("support_blend", fractions)):
        trials[label] = issue._attempt(
            lambda c=coef: (coverage.mix(graph, ref, c), {}), event, domains
        )
    return info


def one(bundle, event):
    """The only allowed data from a forecast event are known design and starts."""
    base = bundle["ctx"]["fit"]
    issue.validate(base["layout"], event)
    domains = base["channel_scope"]["domains"]
    prior = issue.forecast(bundle["ctx"], event)
    decision = bundle["decision"]
    if decision["previous"] != base["artifact_sha256"] or decision[
        "order"
    ] != build.choose(
        base, bundle["graph"], {"model": bundle["stable"]}, bundle["edit"]
    ):
        raise ValueError("Changed previous choice or forecast order")
    trials = prior["attempts"].copy()
    graph = bundle["graph"]
    if graph["status"] == "graph":
        label = graph["projection"]["contract"]["family"]
        trials[label] = issue._attempt(
            lambda: (pipeline.predict(graph, [event])[0], {}), event, domains
        )
    if bundle["stable"]:
        trials["oscillator"] = issue._attempt(
            lambda: (oscillator.predict(bundle["stable"], event), {}), event, domains
        )
    if bundle["edit"] and bundle["edit"].get("choice"):
        trials["protected_response"] = issue._attempt(
            lambda: (preservation.predict(bundle["edit"], [event])[0], {}),
            event,
            domains,
        )
    used = next(k for k in decision["order"] if trials[k]["status"] == "forecast")
    ref = (
        "response_reference"
        if trials["response_reference"]["status"] == "forecast"
        else None
    )
    detail = _comparison(trials, used, ref, decision, event, domains)
    return {
        "design": content_hash(event),
        "method": used,
        "previous": prior["method"],
        "fallback_after_failure": used != decision["order"][0],
        "original_support": prior["support"],
        "unassessed_domains": prior["unassessed_domains"],
        "comparison": detail,
        "attempts": trials,
    }


def predict(root, events):
    if not events or not isinstance(events, list):
        raise ValueError("Expected a nonempty list of input-only events")
    bundle = build.restore(root)
    return locks.plain(
        {
            "choice": bundle["decision"]["artifact_sha256"],
            "scientific_review": bundle["ctx"]["fit"]["scientific_review"],
            "status_of_new_hypotheses": "unresolved",
            "forecasts": [one(bundle, e) for e in events],
        }
    )
