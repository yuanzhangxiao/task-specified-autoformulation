"""Confirm training-only recovery attempts with the ordinary release checks."""

from __future__ import annotations

from math import isfinite

import numpy as np

from autoformalism.research import (
    fit_protection,
    integrated_roster,
    integrated_specification,
    joint_construction,
)
from autoformalism.staged_topology import content_hash
from scripts import protected_response as checks
from scripts import recovery_search as search


def screen(c, spec, train):
    """Reject absent paths, forbidden inputs and proved infeasibility before fitting."""
    support = checks.fit.analyze_support(c, spec, train)
    if (
        support["missing_inputs"]
        or support["missing"]
        or integrated_roster.forbidden_uses(c, spec)
    ):
        return ["unsupported graph"], {}
    proof = checks.fit._diagnose(c, spec, train)
    if proof["mean_excluded"]:
        return ["training mean excluded"], proof
    return checks.fit.common_construction.preflight(c, spec, train)["reasons"], proof


def attempt(e, shot, index, reference=None):
    """Recompute the training metric and protection checks on an independent grid."""
    row = {
        "start": index,
        "steps": e.substeps,
        "shot": shot,
        "terminal_matches": shot.get("success", False),
    }
    if "parameters" not in shot:
        return row | {"violations": [shot["failure"]]}
    p = shot["parameters"]
    fixed = checks.fit.analyze_support(e.contract, e.spec, e.train)["fixed"]
    if any(p[k] != v for k, v in fixed.items()):
        raise ValueError("Frozen parameter changed")
    result = search.replay(e, p)
    issues = result["failures"]
    if "report" not in result:
        return row | {"violations": issues}
    r = result["report"]
    if reference:
        issues += fit_protection.violations(reference, r)
    profile = search.profile_recovery.Profile(e, require_affine=False)
    err = profile.error(e.vector(p))
    score = float(np.sum(profile.matrix(err[..., None]) ** 2))
    return row | {
        "report": r,
        "interval": result["interval"],
        "initial": shot["initial"],
        "training_nmse": result["nmse"],
        "objective": shot["objective"],
        "score": score,
        "violations": sorted(set(issues)),
    }


def agree(rows):
    """Two distinct, settled terminal vectors must pass every required check."""
    return (
        len(rows) == 2
        and checks.fit._agreement(rows, 2)
        and rows[0]["initial"] != rows[1]["initial"]
        and all(
            all(
                isfinite(r[k]) and r[k] >= 0
                for k in ("training_nmse", "objective", "score")
            )
            and r["shot"]["parameters"] == r["report"]["fit"]["parameters"]
            and not r["interval"]["reasons"]
            for r in rows
        )
    )


def confirm(e, rows, proof, pin, name):
    """Keep warning and abstention routes distinct, including after a revision."""
    if not agree(rows):
        return {"reasons": ["unconfirmed terminals"]}
    c, spec, train = e.contract, e.spec, e.train
    result, best = checks._finish(e, rows, proof)
    fit = result["fit"]
    adm = checks.forecast.admit(c, train, spec, result)
    decision = result["decision"]
    review = {
        "action": decision["action"],
        "reasons": decision["reasons"],
        "admission": adm,
        "numerical_agreement": result["numerical_agreement"],
    }
    warning = checks.forecast_acceptance._eligible(review)
    responses = joint_construction.requests(
        c, train, integrated_specification.assess(c, train)
    )
    if warning:
        adm = checks.forecast_acceptance.check(responses, spec, train, result)
    elif not adm:
        adm = joint_construction.check(responses, spec, train, result)
    domain = checks.forecast_domain.check(c, spec, fit, train)
    record = {
        "decision": decision,
        "review": review,
        "information": result["information"],
        "selected": best["start"],
        "nmse": result["nmse"],
        "domain": domain,
        "reasons": sorted(set(adm + (["between-sample domain"] if domain else []))),
    }
    if record["reasons"]:
        return record
    signals = [checks.forecast.inputs(r) for r in train]
    model = {
        "id": name,
        "status": "selected",
        "guarded": True,
        "spec": spec,
        "fit": fit,
        "contract": c,
        "pin": pin,
        "layout": {k: sorted(v) for k, v in signals[0].items() if k != "time"},
    }
    model["artifact_sha256"] = content_hash(model)
    if checks.forecast.predict(model, signals) != [
        r["predicted"] for r in result["curves"]
    ]:
        raise ValueError("Recovery forecast changed on initial-only replay")
    return record | {"route": "warning" if warning else "original", "model": model}
