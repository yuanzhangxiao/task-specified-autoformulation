"""Scientific and trajectory checks for the *realized* corrected vector field.

An added scalar is an untyped one-equation rate. It can change signed activity
and simulated responses but cannot by itself identify a physical transfer,
a pure integrator, or a shared loss. Do not reuse symbolic certificates of the
old dynamics. The legacy adjudicator handles unmodified vectors as before.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from scripts.effect_verifier import checks, pipeline
from scripts.effect_verifier.language import Atom
from scripts.feedback_paths import audit, fit
from scripts.flow_verifier import actors, engine, readout, transfers, verify
from scripts.graph_release import locks
from scripts.hypothesis_selection import evidence, policy
from scripts.mechanism_effects import directions, system, walks
from scripts.mechanism_scope import admission
from scripts.model_discovery import protect
from scripts.verification_feedback import decisions
from scripts.verification_feedback import evidence as legacy

from . import field, screen


@dataclass(frozen=True)
class _Scalar:
    """Presence in a process ledger. No donor, second sink or affine proof."""

    effects: tuple[str, ...]
    factors: tuple[str, ...]
    shape: str = "composite"

    @property
    def edges(self):
        return {(s, self.effects[0][1:]) for s in self.factors}


def _atoms(ctx):
    modes = {
        "route_via": "upstream",
        "gain_via": "positive_relay",
        "weakening": "weakening",
    }
    return sorted(
        {
            Atom(q.source, q.target, modes[q.kind])
            for line in ctx.program.lines
            for q in line.claims
            if q.kind in modes
        }
    )


def realize(t, ctx, model: dict, addition: dict, result: dict):
    """Recompute all edges, activity and interventions with the amended RHS."""
    b, mesh = t.brief, t.data.mesh
    f = field.build(b, model, addition)
    theta = np.asarray(result["theta"], float)
    lo, hi = field.bounds(f, t.data, True)
    if theta.shape != lo.shape or (theta < lo).any() or (theta > hi).any():
        raise ValueError("Outside fitting box")
    x, replay = fit.check(f, mesh, theta)
    if (
        result["issues"]
        or replay["issues"]
        or fit.edge_profile(f, mesh, x, theta) != result["edges"]
    ):
        raise ValueError("Changed activity or ineligible trajectory")
    pred = engine.checked_values(t, result, x)
    # Only the initial conditions and port layout come from the old graph.
    # The process ledger uses the old gain prefix with the NEW net edges.
    skeleton = {
        "option": {"model": model},
        "result": result | {"theta": theta[:-1].tolist()},
    }
    p = audit.Profile.revised(b, skeleton)
    sys = system.fitted(b, mesh, skeleton)
    sys = replace(sys, rhs=f.rhs(sys.x, sys.signals, theta))
    safe = evidence.nonnegative(b, f.model, t.rows)
    actions = ()
    if atoms := _atoms(ctx):
        region = directions.Bounds(
            {(tgt, src): walks.BOTH for src, tgt in p.declared},
            p.latent,
            dict.fromkeys(f.states + f.supplied, walks.BOTH),
        )
        effects, parts = pipeline._responses(sys, region, t.data, result["loss"])
        # Only path and intervention questions are posed to this layer.
        layer = checks.Model(p, None, [], safe, {}, effects, parts)
        actions = tuple(checks.assess(layer, a, "required", "effects") for a in atoms)
    extra = _Scalar(
        ("+" + addition["target"],),
        field.factors(addition),
    )
    ledger = replace(f.model, flows=(*f.model.flows, extra))
    # This envelope allows a potential untied inflow regardless of fitted sign.
    # It cannot earn a transfer witness. No conservation or boundary assumption.
    gains = (*theta[: len(f.model.flows)].tolist(), abs(float(theta[-1])))
    r = actors.Realization(
        p,
        b.y,
        ledger,
        gains,
        frozenset(safe),
        actors.Activity.observed(f, mesh, x, theta),
    )
    return verify.Fit(r, pred, f, theta, actions), sys


def _test(t, ctx, m, sys, q):
    if q.kind == "opposing_recovery":
        return readout.attribute(t, m, q, ctx.steps[q], sys)
    if q.kind == "exclusive_production":
        # A product-rule boundary certificate for the old ODE is inapplicable.
        return transfers.exclusive(m.r, q) | {
            "whole_input": verify.driver_only(m.r, q),
            "domain_certificate": None,
        }
    return engine.refine(m.r, q, verify.positive(m, q, ctx, t.data.mesh))


def assess(t, ctx, model: dict, addition: dict | None, result: dict) -> dict:
    """Read the same binding, forbidden, optional and quantitative statements."""
    if addition is None:
        return legacy.evaluate(t, ctx, {"option": {"model": model}, "result": result})
    m, sys = realize(t, ctx, model, addition, result)
    hard, optional = [admission.formal(t.brief, m.r.profile)], []
    for line in ctx.program.lines:
        for q in line.claims:
            verdict = verify.apply_role(q, _test(t, ctx, m, sys, q))
            (optional if q.role == "optional" else hard).append(
                verdict | {"citation": line.citation}
            )
    for limit in ctx.limits:
        finding = ctx.observations.verify(limit, m.predictions)
        (optional if finding["role"] == "optional" else hard).append(
            finding | {"citation": "quantitative"}
        )
    nz, nf, nc = m.field.model.cost
    record = {
        "loss": result["loss"],
        "cost": [nz, nf + 1, nc + 1],
        "optional": optional,
        "checks": hard,
        "pattern": policy.signature(m.r.profile, hard),
    }
    grade = decisions.candidate("trial", record).grade("protected")
    return locks.plain(
        record
        | {
            "grade": grade,
            "original_grade": grade,
            "coarse": None,
            "routes": [decisions.route(v) for v in hard],
            "limits": [
                "sampled_activity",
                "no_new_tied_process",
                "no_inherited_boundary_certificate",
                "unconfirmed_precision_remains_open",
            ],
        }
    )


def intervals(old: list, new: list) -> list[dict]:
    """An aggregate conflict can hide previously matched individual events."""
    changes = []
    for j, (a, b) in enumerate(zip(old, new, strict=True)):
        if "explicit_interval" not in {a.get("basis"), b.get("basis")}:
            continue
        if a.get("basis") != b.get("basis") or not a.get("events"):
            raise ValueError("Missing quantitative finding")
        for i, (x, y) in enumerate(zip(a["events"], b["events"], strict=True)):
            p, c = x["model"], y["model"]
            if (
                x["observations"] != y["observations"]
                or not p["binding"]
                or any(p[k] != c[k] for k in ("kind", "role", "interval", "binding"))
            ):
                raise ValueError("Unmatched quantitative events")
            if p["status"] != c["status"]:
                changes.append(
                    {
                        "finding": j,
                        "event": i,
                        "from": p["status"],
                        "to": c["status"],
                        "lost": p["status"] == "consistent"
                        or c["status"] == "conflict",
                    }
                )
    return changes


def compare(prior: dict, candidate: dict, *, larger: bool) -> dict:
    """A lower average cannot buy loss of a binding success or companion fit."""
    a, b = prior["result"], candidate["result"]
    old, new = prior["review"]["checks"], candidate["review"]["checks"]
    protections = decisions.differences(old, new)
    events = protect.event_changes(old, new)
    limits = intervals(old, new)
    losses = [
        i
        for i, (x, y) in enumerate(zip(a["per_target"], b["per_target"], strict=True))
        if y > decisions.ceiling(x)
    ]
    reasons = []
    if a["loss"] - b["loss"] <= (screen.margin(a["loss"]) if larger else 1e-12):
        reasons.append("insufficient_reduction")
    if not protections["protected"]:
        reasons.append("binding_regression")
    if any(c["was_matched"] for c in events):
        reasons.append("lost_matched_response")
    if any(c["lost"] for c in limits):
        reasons.append("lost_interval_event")
    if losses:
        reasons.append("companion_regression")
    if max(b["per_event"]) > decisions.ceiling(max(a["per_event"])):
        reasons.append("worst_event_regression")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "checks": protections,
        "responses": events,
        "intervals": limits,
        "degraded_targets": losses,
    }
