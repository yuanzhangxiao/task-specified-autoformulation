"""Evidence for public claims, conditional on the fitted realization.

A path is a structural witness. Its sign is the product of the sampled
partial signs. Neither assertion determines the sign of a complete rollout.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from scripts.feedback_paths import audit, graph
from scripts.feedback_paths.public import Brief


def polarity(profile: audit.Profile, path: tuple[str, ...]) -> str:
    signs = [profile.active.get(edge) for edge in pairwise(path)]
    if None in signs:
        return "inactive"
    if not set(signs) <= {"+", "-"}:
        return "mixed"
    return "-" if signs.count("-") % 2 else "+"


def signed_path(profile: audit.Profile, claim: dict) -> dict:
    """Require a genuine upstream relay or a target's own hidden return."""
    s, t, kind = (claim[k] for k in ("source", "target", "kind"))
    direction, route = kind.split("_")
    if (route == "loop") != (s == t) or route not in {"loop", "relay"}:
        raise ValueError("Wrong source for a signed path")
    want = {"positive": "+", "negative": "-", "return": "either"}[direction]
    routes = [
        {"path": p, "polarity": polarity(profile, p)}
        for p in graph.paths(profile.declared, s, t)
        if set(p[1:-1]).intersection(profile.latent)
    ]
    signs = {p["polarity"] for p in routes}
    if want in signs or (want == "either" and signs - {"inactive"}):
        status = "consistent"
    elif signs.intersection({"mixed", "inactive"}):
        status = "unresolved"
    else:
        status = "conflict"
    return {"status": status, "expected": want, "routes": routes}


def nonnegative(brief: Brief, model: graph.Model, rows: list[dict]) -> set[str]:
    """Use public output domains, hidden stock declarations and fitted driver ranges."""
    safe = {t for t in brief.y if brief.task.domains[brief.keys[t]] != "unspecified"}
    safe.update(z for z, k in zip(model.z, model.hidden, strict=True) if k == "stock")
    for u in brief.u:
        key = brief.keys[u]
        values = [(r["inputs"] | r["auxiliaries"] | r["covariates"])[key] for r in rows]
        if values and all(np.min(v) >= 0 for v in values):
            safe.add(u)
    return safe


def limited_production(
    profile: audit.Profile,
    model: graph.Model,
    theta: list[float],
    safe: set[str],
    s: str,
    t: str,
) -> dict:
    """Look for a positive production process that consumes its own substrate.

    The source and substrate enter one increasing nonnegative product. Its
    gain removes stock and adds to the output or an upstream dynamic state.
    Additional routes can still violate exclusivity, which is checked apart.
    An implicit balance or a different state basis stays unresolved.
    """
    hits = []
    for i, flow in enumerate(model.flows):
        if (
            len(flow.effects) != 2
            or flow.shape in {"sin", "inhibit"}
            or not theta[i]
            or not set(flow.factors) <= safe
            or s not in flow.factors
        ):
            continue
        loss = "-" if theta[i] > 0 else "+"
        if {v[0] for v in flow.effects} != {"+", "-"}:
            continue
        z = next(v[1:] for v in flow.effects if v[0] == loss)
        v = next(v[1:] for v in flow.effects if v[0] != loss)
        if (
            z not in profile.latent
            or z not in flow.factors
            or s in (z, v)
            or profile.active.get((s, z)) != "-"
            or profile.active.get((s, v)) != "+"
            or profile.active.get((z, v)) != "+"
        ):
            continue
        tails = [(t,)] if v == t else graph.paths(set(profile.active), v, t)
        for p in tails:
            if not {s, z}.intersection(p) and polarity(profile, p) == "+":
                hits.append({"process": i, "depleted": z, "route": (s, *p)})
    return {"status": "consistent" if hits else "unresolved", "witnesses": hits}


def classify(
    claim: dict,
    profile: audit.Profile,
    model: graph.Model | None,
    theta: list[float],
    safe: set[str],
    episodes: list[dict],
) -> dict:
    """Keep active bypasses distinct from wrong signs and missing witnesses."""
    k, s, t = (claim[f] for f in ("kind", "source", "target"))
    if k in {
        "positive_relay",
        "negative_relay",
        "positive_loop",
        "negative_loop",
        "return_loop",
    }:
        evidence = signed_path(profile, claim)
    elif k == "limited_production":
        if model is None:
            evidence = {"status": "unresolved", "reason": "no explicit process binding"}
        else:
            evidence = limited_production(profile, model, theta, safe, s, t)
    elif k == "adaptation":
        matched = [e for e in episodes if e["source"] == s and e["target"] == t]
        trials = [e for e in matched if e["informative"]]
        status = "unresolved"
        if trials:
            status = "consistent" if all(e["returns"] for e in trials) else "conflict"
        evidence = {"status": status, "episodes": matched}
    else:
        evidence = profile.test(claim)
    return annotate(claim, evidence)


def annotate(claim: dict, evidence: dict) -> dict:
    """Reserve the veto for an explicit prohibition and an observed bypass."""
    veto = claim["kind"] == "exclusive_relay" and bool(
        evidence["active_paths"]["bypass"]
    )
    return {**claim, **evidence, "veto": veto}
