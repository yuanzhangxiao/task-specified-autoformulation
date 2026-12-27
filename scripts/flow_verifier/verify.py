"""Apply the same verification engine to a new fit or an authenticated replay."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from scripts.effect_verifier import checks
from scripts.effect_verifier import language as old
from scripts.feedback_paths import audit, fit, graph, integrate
from scripts.hypothesis_selection import evidence
from scripts.independent_verifier import observe, training
from scripts.mechanism_scope import admission

from . import actors, process, quantities, response
from .actors import Realization, verdict
from .language import CHAINS, PRIMITIVES, Claim, Program


@dataclass(frozen=True)
class Context:
    """Evidence shared by all fitted candidates. Calibration precedes selection."""

    program: Program
    observations: quantities.Observations
    steps: dict[Claim, response.Comparison]
    pair_cutoff: float
    limits: tuple[quantities.Limit, ...] = ()

    @classmethod
    def build(
        cls,
        data: training.Training,
        program: Program,
        law: dict,
        event_cutoff: float,
        pair_cutoff: float,
        limits: tuple[quantities.Limit, ...] = (),
    ) -> Context:
        obs = quantities.Observations.build(data, law, event_cutoff)
        steps = {}
        for line in program.lines:
            for q in line.claims:
                q.bind(data.brief.u, data.brief.y)
                if q.kind == "opposing_recovery":
                    steps[q] = response.Comparison.build(
                        data, q, obs.sd[q.target], pair_cutoff
                    )
        if any(limit.target not in data.brief.y for limit in limits):
            raise ValueError("Unknown measured role")
        return cls(program, obs, steps, pair_cutoff, limits)


@dataclass(frozen=True)
class Fit:
    r: Realization
    predictions: np.ndarray
    field: integrate.Field | None
    theta: np.ndarray | None
    actions: tuple[dict, ...]

    @classmethod
    def restore(
        cls, t: training.Training, trial: dict, actions: tuple[dict, ...]
    ) -> Fit:
        """Recompute the training loss and edge signatures at full precision."""
        b, m = t.brief, t.data.mesh
        row = trial["result"]
        if row["issues"]:
            raise ValueError("Ineligible fit")
        model = graph.restore(b, trial["option"]["model"])
        field = integrate.Field.build(b, model)
        theta = np.asarray(row["theta"], dtype=float)
        x, check = fit.check(field, m, theta)
        if check["issues"] or fit.edge_profile(field, m, x, theta) != row["edges"]:
            raise ValueError("Changed rate evidence")
        outcome = t.loss(x[: len(b.y)])
        if any(
            not np.allclose(outcome[k], row[k], rtol=1e-8, atol=1e-11)
            for k in ("loss", "per_target", "per_event")
            if k in row
        ):
            raise ValueError("Different prediction error")
        profile = audit.Profile.revised(b, trial)
        safe = evidence.nonnegative(b, model, t.rows)
        r = Realization(
            profile,
            b.y,
            model,
            tuple(theta[: len(model.flows)].tolist()),
            frozenset(safe),
            actors.Activity.observed(field, m, x, theta),
        )
        names = b.task.names("targets")
        curves = m.outputs(x, [integrate.inputs(e) for e in t.rows], names)
        values = np.asarray([[row[k] for k in names] for row in curves])
        return cls(r, values, field, theta, actions)

    def action(self, q: Claim, name: str) -> dict | None:
        found = [
            x
            for x in self.actions
            if (x["source"], x["target"], x["kind"]) == (q.source, q.target, name)
            and x["role"] != "forbidden"
        ]
        if len(found) > 1 and any(found[0]["status"] != x["status"] for x in found):
            raise ValueError("Ambiguous response evidence")
        return found[0] if found else None


def primitive(m: Fit, q: Claim) -> dict:
    """Retain the existing intervention test for sustained self-weakening."""
    p = m.r.profile
    if q.kind == "weakening":
        row = m.action(q, q.kind)
        if row is None:
            return verdict("unresolved", "unavailable_variation")
        return verdict(row["status"], row["basis"])
    if q.kind == "negative_path":
        r = admission.route(p, q.kind, q.source, q.target)
        return verdict(r["status"], "signed_route", routes=r["routes"])
    active = graph.paths(set(p.active), q.source, q.target)
    possible = graph.paths(p.declared, q.source, q.target)
    status = "consistent" if active else "unresolved" if possible else "conflict"
    return verdict(status, "reachability", paths=active)


def relay(m: Fit, q: Claim) -> dict:
    r = m.r
    row = actors.via(r, q)
    if q.kind == "removal_via" or row["status"] != "consistent":
        return row
    route = row["witness"]["path"]
    if set(route[1:-1]) - set(r.profile.latent):
        # Clamping the other outputs cuts this route. The earlier hidden-only
        # perturbation would be testing a different question.
        return row
    name = "upstream" if q.kind == "route_via" else "positive_relay"
    test = m.action(q, name)
    if test is None or test["status"] != "consistent":
        return verdict("unresolved", "unconfirmed_transmission", structure=row)
    return row | {"transmission_check": test["basis"]}


def driver_only(r: Realization, q: Claim) -> str:
    """Earlier contrast with a prohibition on the entire driver, for diagnosis."""
    if r.endpoint != "rate":
        return "unresolved"
    p = r.profile
    trace = graph.mediation(set(p.active), p.latent, q.source, q.target)
    possible = graph.mediation(p.declared, p.latent, q.source, q.target)
    if not possible["relay"] or trace["bypass"]:
        return "conflict"
    if not trace["relay"] or possible["bypass"]:
        return "unresolved"
    return "consistent"


def positive(m: Fit, q: Claim, context: Context, mesh: integrate.Mesh) -> dict:
    if q.kind in PRIMITIVES:
        return primitive(m, q)
    if q.kind in CHAINS:
        return relay(m, q)
    if q.kind == "common_loss":
        return process.common_loss(m.r, q)
    if q.kind == "exclusive_production":
        return process.exclusive(m.r, q) | {"whole_input": driver_only(m.r, q)}
    if q.kind == "accumulated_opposition":
        return actors.opposition(m.r, q)
    if q.kind == "opposing_recovery":
        return response.attribute(
            m.r,
            q,
            context.steps[q],
            m.field,
            mesh,
            m.theta,
            m.predictions[:, m.r.outputs.index(q.target)],
        )
    raise ValueError("Unrecognized predicate")


def apply_role(q: Claim, finding: dict) -> dict:
    status = finding["status"]
    basis = finding["basis"]
    if q.role == "forbidden":
        if status == "consistent":
            status, basis = "conflict", "forbidden_witness"
        elif basis in {
            "no_ordered_route",
            "no_possible_participant_influence",
            "no_affected_actor_reaches_target",
            "all_walks_reinforce",
        } or (status == "conflict" and basis == "reachability"):
            status, basis = "consistent", "structural_exclusion"
        else:
            status, basis = "unresolved", "absence_not_proved"
    return asdict(q) | {
        "status": status,
        "basis": basis,
        "veto": False,
        "evidence": finding,
    }


def check(b, m: Fit, context: Context, mesh: integrate.Mesh) -> dict:
    """Numeric and interpretive evidence remain separate from ranking."""
    hard = [admission.formal(b, m.r.profile)]
    optional = []
    for line in context.program.lines:
        for q in line.claims:
            out = apply_role(q, positive(m, q, context, mesh))
            dest = optional if q.role == "optional" else hard
            dest.append(out | {"citation": line.citation})
    for limit in context.limits:
        out = context.observations.verify(limit, m.predictions)
        (optional if out["role"] == "optional" else hard).append(
            out | {"citation": "quantitative"}
        )
    return {"checks": hard, "optional": optional}


def assess(t: training.Training, trial: dict, context: Context) -> dict:
    """Public entry point for a fresh, admitted typed ODE on a common training clock."""
    if "model" not in trial["option"]:
        raise ValueError("Expected explicit typed equations")
    earlier, _ = observe.assemble(t, trial, set())
    actions = []
    for line in context.program.lines:
        for q in line.claims:
            kind = {"route_via": "upstream", "gain_via": "positive_relay"}.get(
                q.kind, q.kind
            )
            if kind in {"upstream", "positive_relay", "weakening"}:
                atom = old.Atom(q.source, q.target, kind)
                actions.append(checks.assess(earlier, atom, "required", "effects"))
    m = Fit.restore(t, trial, tuple(actions))
    return check(t.brief, m, context, t.data.mesh)
