"""Minimal offset to an unrestricted polynomial at one isolated terminal.

Only the strictly bounded, no-return case can obtain a displacement proof.
The extra constant is computed exactly and rounded up, never fitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from scripts.feedback_paths import graph, integrate
from scripts.graph_completion import offers
from scripts.guarded_completion import certificate
from scripts.joint_admission import features, offset, proof
from scripts.robust_transfer import models


class Ineligible(ValueError):
    """The rule cannot establish an offset within the specified scope."""


def require(cond, why: str):
    if not cond:
        raise Ineligible(why)


@dataclass(frozen=True)
class Terminal(graph.Model):
    """One validated base with a single additional positive constant."""

    def validate(self, brief):
        base = graph.Model if self.hidden else models.Observed
        base(self.hidden, self.flows[:-1]).validate(brief)
        term = self.flows[-1]
        if len(term.effects) != 1:
            raise ValueError("Need a single recipient")
        role = term.effects[0][1:]
        expected = graph.Flow(("+" + role,), "level", ())
        if (
            role not in brief.y
            or brief.task.domains[brief.keys[role]] != "nonnegative"
            or term != expected
            or any(
                not f.factors and any(e[1:] == role for e in f.effects)
                for f in self.flows[:-1]
            )
        ):
            raise ValueError("Invalid or repeated derived constant")


def scope(problem):
    """Restrict the interpretation to fully recorded structural obligations."""
    ctx = problem.context
    return bool(
        ctx.program.covered
        and not ctx.limits
        and all(
            not line.diagnostic
            and not line.remaining
            and all(
                c.kind in {"path", "negative_path", "route_via"} for c in line.claims
            )
            for line in ctx.program.lines
        )
        and not problem.data.noisy
        and problem.data.measured.all()
    )


def build(t, point):
    """Reconstruct the complete rate and prove the result on its actual domain."""
    require(
        point
        and point.get("model")
        and not point.get("addition")
        and "readout" not in point
        and not point["result"]["issues"]
        and point["result"].get("factor", 1) == 1,
        "not_ordinary_flow",
    )
    b = t.brief
    before = proof.inspect(t, point)
    require(before["reason"] == "boundary_open", "no_open_boundary")
    require(
        before["growth"]["bounded_on_finite_horizons_in_domain"], "growth_unresolved"
    )
    missing = [k for k, v in before["faces"].items() if not v["verified"]]
    require(len(missing) == 1 and missing[0] in b.y, "require_one_measured_boundary")
    y = missing[0]
    q = before["faces"][y]
    require(not q["unknown"] and not q["nonnegative"], "not_full_quadratic")
    raw = point["model"]
    g = models.restore(b, raw)
    require(
        not any(not f.factors and any(s[1:] == y for s in f.effects) for f in g.flows),
        "constant_already_present",
    )
    theta = point["result"]["theta"]
    decay = offset.simple_sink(raw, y, theta)
    require(decay is not None and isfinite(decay), "not_isolated_decay")
    face = offset.gap(q["quadratic"])
    require(face["finite"] and face["addition_up"] > 0, "no_finite_positive_gap")
    delta = face["addition_up"]
    coef = Fraction.from_float
    role = b.keys[y]
    sd, unit = [float(t.data.info[key][role]) for key in ("sd", "scale")]
    require(min(sd, unit) > 0 and isfinite(sd) and isfinite(unit), "unusable_units")
    bound = coef(delta) * coef(unit) / (coef(decay) * coef(sd))
    require(bound <= Fraction(str(features.FLOOR)), "large_displacement")
    ex = Terminal(g.hidden, (*g.flows, graph.Flow(("+" + y,), "level", ())))
    f = integrate.Field.build(b, ex)
    n = len(g.flows)
    beta = models.allowed(t, f, [*theta[:n], delta, *theta[n:]], False)
    require(
        ex.edges == g.edges and set(before["faces"]) == set(certificate.states(t, ex)),
        "changed_dependencies",
    )
    stocks = set(before["faces"])
    faces = {v: proof.face(ex, beta, stocks, v) for v in sorted(stocks)}
    growth = proof.growth(ex, beta, stocks)
    require(
        all(v["verified"] for v in faces.values())
        and growth["bounded_on_finite_horizons_in_domain"],
        "unproved_extension",
    )
    result = {
        "target": y,
        "extra_term": n,
        "offset": delta,
        "decay": decay,
        "maximum_sd": float(bound),
        "exact_maximum_sd": str(bound),
        "free_parameter_increment": 0,
        "base_term_count": n,
        "coefficient_count": len(beta),
        "minimum": face,
        "verified": True,
        "inward": True,
        "finite_horizons": True,
        "reason": "certified",
        "growth": growth,
        "faces": faces,
    }
    return f, beta, result


def restore(t, endpoint: dict):
    """A changed offset, appended flow, or certificate must fail closed."""
    raw = endpoint["model"]
    n = len(raw["flows"]) - 1
    theta = endpoint["result"]["theta"]
    prior = {
        "model": raw | {"flows": raw["flows"][:-1]},
        "addition": None,
        "result": {"theta": [*theta[:n], *theta[n + 1 :]], "issues": []},
    }
    f, beta, cert = build(t, prior)
    if (
        endpoint.get("addition") is not None
        or endpoint["result"]["issues"]
        or endpoint["result"].get("factor", 1) != 1
        or "readout" in endpoint
        or offers.plain(f.model) != raw
        or beta.tolist() != theta
        or cert != endpoint["boundary"]
    ):
        raise ValueError("Invalid analytic model")
    return f, beta
