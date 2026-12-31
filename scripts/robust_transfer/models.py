"""Honor the ordinary graph contract, with a small explicit observed-only limit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.feedback_paths import audit as profile
from scripts.feedback_paths import fit, graph, integrate
from scripts.feedback_paths.public import Brief
from scripts.flow_verifier import actors, engine, verify
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import audit, field
from scripts.graph_release import locks
from scripts.hypothesis_selection import evidence, policy
from scripts.model_discovery import describe, inputs
from scripts.protected_functions import diagnosis
from scripts.verification_feedback import decisions


@dataclass(frozen=True)
class Observed(graph.Model):
    """No dummy hidden driver. Enforce the inherited constraints on actual states."""

    def validate(self, brief: Brief) -> None:
        if self.hidden or not 1 <= len(self.flows) <= graph.MAX_FLOWS:
            raise ValueError("Expected an observed-only graph")
        if {a[1:] for f in self.flows for a in f.effects} != set(brief.y):
            raise ValueError("Missing or undeclared rate")
        if {s for f in self.flows for s in f.factors} - set(brief.keys):
            raise ValueError("Unbound factor in observed graph")
        signatures = set()
        for f in self.flows:
            # A global flip leaves the ratio of the two incidence signs unchanged.
            x = f.canonical({})
            key = (
                x.shape,
                x.factors,
                tuple((a[1:], a[0] == x.effects[0][0]) for a in x.effects),
            )
            if key in signatures:
                raise ValueError("Duplicate process up to sign")
            signatures.add(key)
        if missing := graph.missing(brief, (), self.edges):
            raise ValueError("Missing " + ", ".join(missing))


def restore(b: Brief, raw: dict) -> graph.Model:
    """Unchanged restoration for every graph accepted by the previous grammar."""
    if raw.get("hidden") != [] and raw.get("hidden") != ():
        return graph.restore(b, raw)
    ids.exact(raw, {"hidden", "flows"})
    flows = []
    for item in raw["flows"]:
        ids.exact(item, {"effects", "shape", "factors", "free"})
        flows.append(
            graph.Flow(
                tuple(item["effects"]),
                item["shape"],
                tuple(item["factors"]),
                item["free"],
            )
        )
    result = Observed((), tuple(flows))
    result.validate(b)
    return result


def build(b: Brief, raw: dict, addition: dict | None) -> integrate.Field:
    if raw["hidden"]:
        return field.build(b, raw, addition)
    if addition is not None:
        raise ValueError("No function correction on an observed-only reduction")
    return integrate.Field.build(b, restore(b, raw))


def require_scope(ctx: verify.Context) -> None:
    if any(
        q.kind not in ("path", "negative_path")
        for line in ctx.program.lines
        for q in line.claims
    ):
        raise ValueError("Observed-only reduction outside the path review scope")


def allowed(t, f: integrate.Field, theta, has_term: bool) -> np.ndarray:
    point = np.asarray(theta, float)
    lo, hi = field.bounds(f, t.data, has_term)
    if (
        point.shape != lo.shape
        or not np.isfinite(point).all()
        or (point < lo).any()
        or (point > hi).any()
    ):
        raise ValueError("Invalid bounded point")
    return point


def review(
    problem: inputs.Problem, raw: dict, addition: dict | None, result: dict
) -> dict:
    """Reconstruct path and active-edge evidence on the realized equations."""
    t, ctx = problem.data, problem.context
    if raw["hidden"]:
        return audit.assess(t, ctx, raw, addition, result)
    require_scope(ctx)
    b, mesh = t.brief, t.data.mesh
    f = build(b, raw, addition)
    p = allowed(t, f, result["theta"], False)
    x, status = fit.check(f, mesh, p)
    if (
        status["issues"]
        or result["issues"]
        or fit.edge_profile(f, mesh, x, p) != result["edges"]
    ):
        raise ValueError("Unqualified endpoint or changed edge evidence")
    active = {
        (e["source"], e["target"]): e["sign"] for e in result["edges"] if e["active"]
    }
    if graph.missing(b, (), set(active)):
        raise ValueError("Missing active path")
    tied = profile.shared_loss(b, f.model, p, active)
    pr = profile.Profile((), f.model.edges, active, tied, result["edges"])
    realization = actors.Realization(
        pr,
        b.y,
        f.model,
        tuple(p[: len(f.model.flows)]),
        frozenset(evidence.nonnegative(b, f.model, t.rows)),
        actors.Activity.observed(f, mesh, x, p),
    )
    assessed = verify.Fit(realization, engine.checked_values(t, result, x), f, p, ())
    checked = verify.check(b, assessed, ctx, mesh)
    hard = checked["checks"]
    row = checked | {
        "loss": result["loss"],
        "cost": f.model.cost,
        "pattern": policy.signature(pr, hard),
    }
    grade = decisions.candidate("observed", row).grade("protected")
    return locks.plain(
        row
        | {
            "grade": grade,
            "original_grade": grade,
            "coarse": None,
            "routes": [decisions.route(v) for v in hard],
        }
    )


def floor(t, raw: dict) -> dict[str, float]:
    """Pre-fit check. Compute each full target floor once, never sum input floors."""
    if (
        t.noisy
        or not t.measured.all()
        or t.brief.task.initialization != "common_hidden_preparation"
        or t.brief.task.parameters != "shared"
        or t.brief.task.interpolation != "piecewise_linear"
    ):
        raise ValueError("Unsupported exact-history projection")
    g = restore(t.brief, raw)
    out = {}
    for y in t.brief.y:
        scope = diagnosis.ancestors(g.edges, y)
        supplied = tuple(u for u in t.brief.u if u in scope)
        out[y] = diagnosis._floor(t, y, supplied)["bound"]
    return out


def equations(b: Brief, point: dict | None) -> list[str]:
    """Render normalized equations. Full-precision parameters live in the model."""
    if point is None:
        return []
    theta = point["result"]["theta"]
    if "readout" in point:
        return describe.integral(b, point["readout"], theta)
    raw, addition = point["model"], point["addition"]
    if raw["hidden"]:
        return field.equations(b, raw, addition, theta)
    f = build(b, raw, addition)
    if len(theta) != f.count:
        raise ValueError("Parameter order mismatch")
    rhs = {y: [] for y in b.y}
    for j, flow in enumerate(f.model.flows):
        args = []
        if flow.factors:
            x, *tail = flow.factors
            width = theta[f.widths[j]] if j in f.widths else None
            args = [describe.term(flow.shape, x, width), *tail]
        for effect in flow.effects:
            gain = theta[j] if effect[0] == "+" else -theta[j]
            rhs[effect[1:]].append("·".join([f"({gain:.12g})", *args]))
    return [f"d{y}/ds = " + " + ".join(terms) for y, terms in rhs.items()]
