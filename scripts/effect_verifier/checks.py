"""Separate what a model contains from how it responds to an intervention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from scripts.feedback_paths import audit, graph
from scripts.hypothesis_selection import evidence
from scripts.mechanism_effects import measure, questions
from scripts.mechanism_scope import admission
from scripts.process_evidence import determine

from .language import Atom

Policy = Literal["routes", "effects", "analytic"]
POLICIES = ("routes", "effects", "analytic")
SIGNALS = {
    "weakening": ("via", "negative"),
    "reinforcement": ("via", "positive"),
    "opposition": ("alignment", "negative"),
    "higher_level": ("free", "positive"),
    "lower_level": ("free", "negative"),
    "increases_rate": ("direct", "positive"),
    "decreases_rate": ("direct", "negative"),
}
LOOPS = {"weakening": "negative_loop", "reinforcement": "positive_loop"}
RELAYS = {
    "upstream",
    "positive_relay",
    "negative_relay",
    "exclusive_relay",
    "return_loop",
}
TRUTH = {"consistent", "conflict", "unresolved"}


def result(status: str, basis: str, **details):
    if status not in TRUTH:
        raise ValueError("Unexpected scientific outcome")
    return {"status": status, "basis": basis, **details}


@dataclass(frozen=True)
class Model:
    """A bound model. The checker has no prose, scores or task identifier."""

    profile: audit.Profile
    flow: graph.Model | None
    theta: list[float]
    safe: set[str]
    recovery: dict[tuple[str, str], dict]
    effects: dict
    parts: dict

    def channel(self, a: Atom):
        def select(rows):
            found = [
                r for r in rows if (r["source"], r["target"]) == (a.source, a.target)
            ]
            if len(found) > 1:
                raise ValueError("Duplicate effect channel")
            return found[0] if found else None

        return select(self.effects.get("pairs", [])), select(self.parts.get("rows", []))


def _active_route(p, a: Atom):
    declared = graph.paths(p.declared, a.source, a.target)
    live = graph.paths(set(p.active), a.source, a.target)
    return result(
        "consistent" if live else "unresolved" if declared else "conflict",
        "reachability",
        active=live,
        declared=declared,
    )


def structure(m: Model, a: Atom):
    """Hard topology and common-process checks, independent of the effect policy."""
    p = m.profile
    s, t, k = a.source, a.target, a.kind
    level = m.effects.get("endpoint") == "level"
    if k == "path":
        return _active_route(p, a)
    if k in admission.PATH | admission.RETURN:
        r = admission.route(p, k, s, t)
    elif k in {"accumulation", "shared_loss", "limited_production"}:
        if k == "accumulation":
            r = determine.accumulated(p, m.flow, m.theta, t)
        elif k == "shared_loss":
            r = p.test({"kind": k, "source": s, "target": t})
        elif m.flow is not None:
            r = evidence.limited_production(p, m.flow, m.theta, m.safe, s, t)
        else:
            return result("unresolved", "no_explicit_flow")
    elif k == "opposition":
        r = determine.opposition(p, s, t)
    elif k == "adaptation":
        r = m.recovery.get((s, t))
        if r is None:
            return result("unresolved", "no_matched_schedules")
        return result(r["status"], "matched_schedules", detail=r)
    elif k in {"higher_level", "lower_level"}:
        return result("unresolved", "level_needs_intervention")
    elif level and k in {"increases_rate", "decreases_rate"}:
        return result("unresolved", "observation_has_no_rate")
    elif level and k in RELAYS:
        # The input enters an observation law. Its substituted derivative does
        # not establish a drive into a hidden state before first reaching y.
        if (
            k == "exclusive_relay"
            and graph.mediation(set(p.active), p.latent, s, t)["bypass"]
        ):
            return result("conflict", "active_bypass", bypass=True)
        return result("unresolved", "algebraic_feedback")
    else:
        name = LOOPS.get(k, "hidden_relay" if k == "upstream" else k)
        r = evidence.classify(
            {"kind": name, "source": s, "target": t}, p, m.flow, m.theta, m.safe, []
        )
    return result(r["status"], "graph", detail=r, bypass=bool(r.get("veto")))


def intervention(m: Model, a: Atom, quantity: str, direction: str, *, strict=False):
    """Support from exact effects, then qualified observations. Keep their scopes."""
    r, p = m.channel(a)
    if (
        r is None
        or quantity not in r["measurements"]
        or (
            a.kind in {"increases_rate", "decreases_rate"}
            and m.effects["endpoint"] != "rate"
        )
    ):
        return result("unresolved", "undefined_intervention")
    q = questions.ask(r, p, m.effects["endpoint"], quantity, direction)
    sense = r["measurements"][quantity]
    sample = {k: sense[k] for k in ("event_counts", "min", "max", "mesh", "peak")}
    q["sample"] = sample
    stable = (
        m.effects["max_discrepancy"] <= measure.MESH and sense["mesh"] <= measure.MESH
    )
    proof = q["analytic"]
    grid = q["grid"]
    if stable and (
        (proof in {"proved", "weak_bound"} and grid in {"opposite", "both_signs"})
        or (proof == "ruled_out" and grid in {"witnessed", "one_sign"})
    ):
        # A discrepancy may indicate unresolved early-time structure even if
        # later samples look adequate. Neither side may silently overrule it.
        return result("unresolved", "scope_or_resolution", effect=q)
    if proof == "proved":
        return result("consistent", "analytic", effect=q)
    if not stable or grid == "unresolved":
        return result("unresolved", "integration", effect=q)
    if grid == "opposite":
        return result("conflict", "opposite_on_grid", effect=q)
    if grid in {"one_sign", "witnessed"} and not strict:
        return result("consistent", "training_grid", effect=q)
    if grid in {"one_sign", "witnessed"}:
        return result("unresolved", "needs_proof", effect=q)
    # A zero linearization does not exclude a higher-order mechanism.
    reason = "mixed_signs" if grid == "both_signs" else "no_resolved_signal"
    return result("unresolved", reason, effect=q)


def _hidden_only_paths(m: Model, a: Atom) -> bool:
    """A clamp at other measured coordinates could interrupt a longer relay."""
    p = m.profile
    routes = graph.mediation(p.declared, p.latent, a.source, a.target)["relay"]
    return bool(routes) and all(set(row[1:-1]) <= set(p.latent) for row in routes)


def positive(m: Model, a: Atom, mode: Policy):
    """Test the positive assertion before applying the language modality."""
    if mode not in POLICIES:
        raise ValueError("Unknown decision policy")
    if mode != "routes" and a.kind in SIGNALS:
        return intervention(m, a, *SIGNALS[a.kind], strict=mode == "analytic")
    r = structure(m, a)
    if mode == "routes" or r["status"] != "consistent":
        return r
    if a.kind in RELAYS and _hidden_only_paths(m, a):
        # A requested signed pathway need not dominate all its competitors.
        # Check a nonzero first variation, not a universal sign of the sum.
        test = intervention(m, a, "via", "active", strict=mode == "analytic")
        return {**test, "structure": r}
    if a.kind == "adaptation":
        # A measured return is not enough to attribute it to internal dynamics.
        # Require internal action, but allow a model without a direct input term.
        test = intervention(m, a, "contrast", "active", strict=mode == "analytic")
        if mode == "analytic" and test["status"] == "consistent":
            test = result("unresolved", "recovery_requires_behavior", contrast=test)
        return {**test, "structure": r}
    return r


def assess(m: Model, a: Atom, role: str, mode: Policy):
    """A missing sufficient witness is not affirmative proof of a prohibition."""
    if role not in {"required", "forbidden", "optional"}:
        raise ValueError("Unknown modality")
    raw = positive(m, a, mode)
    status = raw["status"]
    basis = raw["basis"]
    if role == "forbidden":
        if status == "consistent":
            status, basis = "conflict", "forbidden_witness"
        elif a.kind in {
            "path",
            "upstream",
            "positive_path",
            "negative_path",
            "positive_relay",
            "negative_relay",
            "inhibitory_return",
            "excitatory_return",
            "return_loop",
            "increases_rate",
            "decreases_rate",
            "exclusive_relay",
        } and (
            m.effects.get("endpoint") == "rate"
            and (
                not graph.paths(m.profile.declared, a.source, a.target)
                if a.kind == "path"
                else admission.excluded(
                    m.profile,
                    "hidden_relay" if a.kind == "upstream" else a.kind,
                    a.source,
                    a.target,
                )
            )
        ):
            status, basis = "consistent", "absence_by_structure"
        else:
            status, basis = "unresolved", "absence_not_established"
    return {
        "kind": a.kind,
        "source": a.source,
        "target": a.target,
        "role": role,
        "status": status,
        "basis": basis,
        "positive": raw,
        "veto": bool(
            role == "required" and a.kind == "exclusive_relay" and raw.get("bypass")
        ),
    }
