"""Interpret a sealed assessment without changing its predictions or decisions.

This optional reporting layer withholds probabilities with no genuine model
comparison and detects exact affine redundancy in supplied signals. No truth
labels, benchmark names or target outcomes at prediction time enter the rule.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.orion_training import public_rows

from . import (
    bayes,
    causal_assess,
    frozen,
    locks,
    minimax,
    projection,
    release,
    risk,
    specification,
)
from .topology import Fact


def implementation() -> dict:
    return {
        "release": frozen.implementation(),
        "report": locks.revision("risk", "disclosure"),
        "scope": "scientific-report-1",
    }


def relations(designs: list[dict]) -> dict:
    """Return integer witnesses for same-role affine signal dependencies."""
    if not designs or any("targets" in d for d in designs):
        raise ValueError("Outcome-free designs only")
    witnesses = {}
    for role in ("inputs", "auxiliaries", "covariates"):
        names = sorted(designs[0][role])
        if any(sorted(d[role]) != names for d in designs):
            raise ValueError("Signal list differs")
        if not names:
            continue
        signals = np.array(
            [
                np.concatenate([np.atleast_1d(d[role][k]) for d in designs])
                for k in names
            ],
            float,
        )
        if not np.isfinite(signals).all():
            raise ValueError("Nonfinite design")
        constant = signals[0] * 0 + 1.0
        for v in minimax._kernel(np.vstack([constant, signals])):
            for j, name in enumerate(names, 1):
                if not v[j] or name in witnesses:
                    continue
                witnesses[name] = {
                    "role": role,
                    "intercept": str(v[0]),
                    "coefficients": {
                        k: str(a) for k, a in zip(names, v[1:], strict=True) if a
                    },
                    "constant": bool(np.all(signals[j - 1] == signals[j - 1, 0])),
                }
    return witnesses


def _sources(claim: bayes.Claim) -> set[str]:
    return {f.source for terms in [*claim.required, claim.forbidden] for f in terms}


def report_one(
    claim: bayes.Claim, related: dict, statement: dict | None, rule: str
) -> dict:
    """Report model probabilities only for an informative two-sided roster.

    Withholding on any implicated alias is conservative for conjunctions and
    disjunctions. The group claim might be identifiable when its parts are not.
    """
    affected = sorted(_sources(claim).intersection(related))
    if affected:
        status = "insufficient_independent_variation"
    elif rule == "paired":
        status = "paired_evidence_only"
    elif not statement or not statement["nominal_both_sides"]:
        status = "missing_model_comparison"
    else:
        status = "conditional_comparison"
    if rule not in ("gaussian", "paired"):
        raise ValueError("Unknown assessment")
    available = status == "conditional_comparison"
    if available:
        interval = statement["alias_and_outside"]
        lo, hi = interval["lower"], interval["upper"]
        p = statement["posterior_named"]
        if p is None or not 0 <= p <= 1 or not 0 <= lo <= hi <= 1:
            raise ValueError("Invalid conditional probability")
    else:
        lo, hi, p = 0.0, 1.0, None
    return {
        "status": status,
        "affected_sources": affected,
        "report_probability": p,
        "report_lower": lo,
        "report_upper": hi,
        "robust_point": (lo + hi) / 2 if rule == "gaussian" else None,
        "worst_regret": ((hi - lo) / 2) ** 2 if rule == "gaussian" else None,
    }


def assess(c: dict, designs: list[dict], issued: dict, evidence: dict) -> dict:
    """Use the issued means for risk and the prior assessment for conclusions."""
    if evidence["status"] != "assessed" or evidence[
        "prediction_digest"
    ] != content_hash(issued):
        raise ValueError("Unbound evidence")
    related = relations(designs)
    rule = evidence["rule"]
    named = evidence["bayesian"]
    if (named is not None) != (rule == "gaussian"):
        raise ValueError("Inconsistent probability model")
    law = None
    if named:
        law = projection.Mixture.bank(issued, c["independent_gaussian_sd"], reserve=0)
        supports = [
            frozenset(Fact(*x) for x in issued["members"][name]["support"])
            for name in sorted(issued["members"])
        ]
    rows = {}
    for key, h in causal_assess._statements(c).items():
        r = report_one(h, related, named["statements"][key] if named else None, rule)
        if law is not None:
            labels = np.array([h.holds(g) for g in supports], bool)
            r["roster_design_risk"] = risk.bounds(law, labels)
        rows[key] = r
    return {
        "relations": related,
        "statements": rows,
        "rule": rule,
        "review": evidence["review"]["action"],
        "scope": (
            "Roster sensitivity only. A withheld probability is unknown. "
            "The midpoint minimizes worst Brier regret. "
            "It does not estimate the chance of scientific correctness."
        ),
    }


def run(root: Path, source: Path, public: Path) -> dict:
    """Bind the public text, training rows and issued bank to the original export."""
    with _lock(root):
        text, rows = release.packet(public)
        rows = public_rows(text, rows)
        export = sealed_read(source / "export.json")
        code = implementation()
        if (
            export["protocol"] != frozen.VERSION
            or export["semantics"] != content_hash(code["release"])
            or export["public"] != content_hash([text, rows])
            or export["training_only"] is not True
        ):
            raise ValueError("Changed release or public data")
        pin = locks.pin(root, {"export": export["artifact_sha256"]}, code)
        evidence = export["evidence"]
        if evidence["status"] == "assessed":
            base, c, _, issued = specification._inputs(source / "base", text, rows)
            if export["base"]["digest"] != base["artifact_sha256"]:
                raise ValueError("Different model")
            result = assess(c, [inputs(r) for r in rows], issued, evidence)
        else:
            result = {"statements": {}, "scope": "No assessed probabilistic claim"}
        if implementation() != code:
            raise ValueError("Implementation changed")
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "export": export["artifact_sha256"],
                "assessment": evidence["status"],
                "deployment": export["route"],
                **locks.plain(result),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "public"):
        cli.add_argument("--" + key, required=True, type=Path)
    opt = cli.parse_args()
    print(json.dumps(run(opt.root, opt.source, opt.public), indent=2))
