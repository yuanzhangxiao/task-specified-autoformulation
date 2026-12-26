"""Scientific conclusions are about specified processes on realized equations."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from scripts import controlled_recovery
from scripts.feedback_paths import audit, graph, integrate
from scripts.feedback_paths.public import Brief
from scripts.hypothesis_selection import episodes, evidence, policy

from . import coordinates, interpret, optimize


def accumulated(profile: audit.Profile, model: graph.Model | None, theta, target):
    """A deliberately strong witness. Other accumulators may be meaningful."""
    rows = []
    if model is not None:
        for z in profile.latent:
            incoming = [
                (f, theta[i])
                for i, f in enumerate(model.flows)
                if z in {e[1:] for e in f.effects} and theta[i] != 0
            ]
            pure = bool(
                len(incoming) == 1
                and incoming[0][0].shape == "level"
                and incoming[0][0].factors == (target,)
            )
            active = (target, z) in profile.active and (z, target) in profile.active
            rows.append(
                {
                    "state": z,
                    "pure": pure,
                    "active": active,
                    "terms": len(incoming),
                    "direct_sources": sorted(s for s, v in profile.active if v == z),
                }
            )
    return {
        "status": (
            "consistent"
            if any(r["pure"] and r["active"] for r in rows)
            else "unresolved"
        ),
        "integrators": rows,
    }


def opposition(profile: audit.Profile, s: str, t: str):
    """An opposite-sign parallel action or a signed negative return to the output."""
    chains = graph.mediation(set(profile.active), profile.latent, s, t)
    background = {evidence.polarity(profile, p) for p in chains["bypass"]} & {"+", "-"}
    relay = {evidence.polarity(profile, p) for p in chains["relay"]} & {"+", "-"}
    feedback = {evidence.polarity(profile, p) for p in chains["feedback"]}
    supported = bool(
        background
        and ("-" in feedback or any(x != y for x in background for y in relay))
    )
    return {
        "status": "consistent" if supported else "unresolved",
        "parallel": sorted(relay),
        "driving": sorted(background),
        "feedback": sorted(feedback),
    }


def recovery(brief, rows, curves, claim, profile):
    """Check drift separately from a return on the stimulated trajectory."""
    s, t = claim["source"], claim["target"]
    finding = controlled_recovery.assess(brief, rows, curves, s, t)
    paths = graph.mediation(set(profile.active), profile.latent, s, t)
    driven = bool(paths["relay"] or (paths["bypass"] and paths["feedback"]))
    if not driven and finding["status"] == "consistent":
        finding["status"] = "unresolved"
    legacy = evidence.classify(
        claim, profile, None, [], set(), episodes.inspect(brief, rows, curves)
    )
    if legacy["status"] == "conflict":
        finding["status"] = "conflict"
    elif legacy["status"] == "unresolved" and finding["status"] == "consistent":
        finding["status"] = "unresolved"
    finding.update(internal=driven, prior_absolute=legacy["status"])
    return finding


def common(b, rows, record):
    """Restore only typed mathematical objects. All new results are rechecked."""
    option = record["option"]
    if "model" in option:
        m = graph.restore(b, option["model"])
        p = audit.Profile.revised(b, record)
        return m, p, m.cost, evidence.nonnegative(b, m, rows)
    spec = coordinates.Link.restore(b, option["readout"])
    detail = record["result"]["edges"]
    signs = {(v["source"], v["target"]): v["sign"] for v in detail if v["active"]}
    if signs.keys() != spec.edges:
        raise ValueError("Missing signed readout role")
    return (
        None,
        audit.Profile(("z1",), spec.edges, signs, None, detail),
        spec.cost,
        set(),
    )


def evaluate(b: Brief, data: integrate.Data, rows, record, key, bound):
    if record["result"]["issues"]:
        raise ValueError("Ineligible trial")
    theta = record["result"]["theta"]
    m, p, cost, safe = common(b, rows, record)
    curves = None
    results = {}
    for claim in bound["strict"]:
        kind = claim["kind"]
        s, t = claim["source"], claim["target"]
        if kind == "accumulation":
            check = accumulated(p, m, theta, t)
        elif kind == "opposition":
            check = opposition(p, s, t)
        elif kind == "adaptation":
            if curves is None:
                x = optimize.trajectory(b, data, record["option"], np.array(theta))
                measured, _ = optimize.score(data, x, [])
                if not np.isclose(
                    measured, record["result"]["loss"], rtol=1.0e-8, atol=1.0e-10
                ):
                    raise ValueError("Changed training response")
                curves = data.mesh.outputs(
                    x, [integrate.inputs(r) for r in rows], b.task.names("targets")
                )
            check = recovery(b, rows, curves, claim, p)
        elif m is None and kind in {"increases_rate", "decreases_rate"}:
            check = {"status": "unresolved", "reason": "observation is algebraic"}
        elif m is None and kind in interpret.RELAY:
            # The readout drives its own integral. Substitution creates an effective
            # input derivative of the hidden rate, not an independent upstream edge.
            check = {
                "status": "unresolved",
                "reason": "drive through algebraic readout",
            }
        else:
            check = evidence.classify(claim, p, m, theta, safe, [])
        results[interpret.identity(claim)] = evidence.annotate(claim, check)
    out = {}
    for mode in ("process", "strict"):
        grades = [results[interpret.identity(c)] for c in bound[mode]]
        out[mode] = policy.Candidate(
            key,
            record["result"]["loss"],
            cost,
            policy.signature(p, grades),
            tuple(grades),
            (),
        )
    return out


def inherited(parent: policy.Candidate, bound: dict):
    """A missing process binding in a historical parent gives no new support."""
    out = {}
    for mode in ("process", "strict"):
        by_id = {interpret.identity(c): c for c in parent.findings}
        grades = tuple(
            by_id[interpret.identity(c)]
            if (c["kind"] != "adaptation" and interpret.identity(c) in by_id)
            else c
            | {
                "veto": False,
                "status": "unresolved",
                "reason": "parent lacks process audit",
            }
            for c in bound[mode]
        )
        out[mode] = replace(parent, findings=grades, earlier=())
    return out
