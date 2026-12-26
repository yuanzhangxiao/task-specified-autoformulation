"""A scalar accumulated discrepancy with an instantaneous observation equation.

Supplied signals are linearly interpolated, even in the nonlinear readout.
The two measured starts are constant per-event regressors. Only the integral
coordinate evolves. It starts at zero for every trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from scripts.feedback_paths import graph, integrate, issue
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.flow_solve import _step


@dataclass(frozen=True)
class Link:
    link: str
    drive: str
    feedback: str
    maximum: float
    source: str
    target: str

    def __post_init__(self):
        if (
            self.link not in ("linear", "log", "odds")
            or self.drive not in ("level", "sat", "asinh", "log", "ratio", "tanh")
            or self.feedback not in ("linear", "quadratic", "cubic", "mixed")
            or not np.isfinite(self.maximum)
            or self.maximum <= 0
        ):
            raise ValueError("Unknown readout or training scale")

    @property
    def names(self):
        return (
            "rate",
            "return",
            "response",
            *(("width",) if self.drive != "level" else ()),
            *(("gap",) if self.drive == "ratio" else ()),
            *(("third",) if self.feedback == "mixed" else ()),
            *(("margin",) if self.link == "odds" else ()),
        )

    @property
    def cost(self):
        return (
            1,
            3 + int(self.feedback == "mixed"),
            int(self.link != "linear")
            + int(self.drive != "level")
            + int(self.drive == "ratio")
            + int(self.feedback != "linear"),
        )

    def validate(self, b: Brief):
        if (
            b.y != (self.target,)
            or self.source not in b.u
            or b.task.initialization != "common_hidden_preparation"
            or self.source
            in {k for k, v in b.keys.items() if v in b.task.names("fixed_covariates")}
            or (
                self.link != "linear"
                and b.task.domains[b.keys[self.target]] != "positive"
            )
            or (
                self.feedback == "quadratic"
                and b.task.domains[b.keys[self.target]] == "unspecified"
            )
        ):
            raise ValueError("Incompatible observation law")
        missing = graph.missing(b, ("z1",), self.edges)
        if missing:
            raise ValueError("Cannot meet formal requirements")

    @property
    def edges(self):
        return {(self.target, "z1"), ("z1", self.target), (self.source, self.target)}

    def bounds(self):
        limits = {
            "rate": (-100.0, 100.0),
            "return": (1.0e-8, 100.0),
            "response": (-100.0, 100.0),
            "width": (1.0e-5, 100.0),
            "gap": (1.0e-5, 100.0),
            "margin": (1.0e-9, 10.0),
            "third": (0.0, 100.0),
        }
        return np.array([limits[k] for k in self.names]).T

    def check(self, theta):
        lo, hi = self.bounds()
        p = np.asarray(theta, dtype=float)
        if p.shape != lo.shape or not (np.isfinite(p) & (p >= lo) & (p <= hi)).all():
            raise ValueError("Out of range readout parameters")
        return dict(zip(self.names, p, strict=True))

    @classmethod
    def restore(cls, b: Brief, doc: dict) -> Link:
        ids.exact(doc, set(cls.__annotations__))
        spec = cls(**doc)
        spec.validate(b)
        return spec

    def change(self, u, p, lib=np):
        """The odd log extension has a continuous first derivative at zero."""
        if self.drive == "level":
            return u
        w = p["width"]
        if self.drive == "sat":
            return u / (w + lib.fabs(u))
        if self.drive == "asinh":
            return np.arcsinh(u / w) if lib is np else ca.asinh(u / w)
        if self.drive == "tanh":
            return lib.tanh(u / w)

        def logarithm(scale):
            if lib is np:
                return np.sign(u) * np.log1p(np.abs(u) / scale)
            return ca.if_else(u >= 0, ca.log1p(u / scale), -ca.log1p(-u / scale))

        value = logarithm(w)
        if self.drive == "ratio":
            value -= logarithm(w + p["gap"])
        return value

    def transform(self, y, p, lib=np):
        if self.link == "linear":
            return y
        if self.link == "log":
            return lib.log(y)
        return lib.log(y / (self.maximum + p["margin"] - y))

    def read(self, z, u, y0, u0, p, lib=np):
        change = self.change(u, p, lib) - self.change(u0, p, lib)
        q = self.transform(y0, p, lib) + z + p["response"] * change
        if self.link == "linear":
            return q
        if self.link == "log":
            return lib.exp(q)
        # Avoid overflow or rounding to zero when q is a large negative.
        bound = self.maximum + p["margin"]
        if lib is np:
            from scipy.special import expit

            return bound * expit(q)
        return bound * ca.if_else(
            q < 0, ca.exp(q) / (1 + ca.exp(q)), 1 / (1 + ca.exp(-q))
        )

    def terms(self, y):
        if self.feedback == "mixed":
            return [y, y**3]
        return [y ** {"linear": 1, "quadratic": 2, "cubic": 3}[self.feedback]]

    def rate(self, y, p):
        return p["rate"] - p["return"] * self.terms(y)[0] - p.get("third", 0.0) * y**3

    def equilibrium(self, p) -> bool:
        """Finite interior attracting equilibrium, when certified by monotonicity."""
        if self.feedback == "quadratic" and p["rate"] <= 0:
            return False
        if self.link != "linear" and p["rate"] <= 0:
            return False
        return self.link != "odds" or bool(self.rate(self.maximum + p["margin"], p) < 0)


class Solver:
    """Integrate only z. Differentiate the state update AND the observation map."""

    def __init__(
        self, b: Brief, spec: Link, mesh: integrate.Mesh, parts: int, *, tangent=False
    ):
        spec.validate(b)
        if parts <= 0:
            raise ValueError("Expected positive substep count")
        self.spec, self.parts, self.tangent = spec, parts, tangent
        self.np = len(spec.names)
        m = mesh.batch
        self.n = m.delta.size
        i = b.u.index(spec.source)
        self.initials = m.initials[0]
        reset = m.reset.astype(bool)
        extra = np.vstack(
            (np.repeat(self.initials, m.sizes), np.repeat(m.left[i, reset], m.sizes))
        )
        left = np.vstack((m.left[i], extra))
        right = np.vstack((m.right[i], extra))
        self.args = (
            np.zeros((1, self.n)),
            m.reset[None, :],
            m.delta[None, :],
            left,
            right,
        )
        self.start = np.zeros(1 + self.np * int(tangent))
        x = ca.SX.sym("memory")
        u = ca.SX.sym("known", 3)
        v = ca.SX.sym("coef", self.np)
        p = {k: v[j] for j, k in enumerate(spec.names)}
        y = spec.read(x, u[0], u[1], u[2], p, ca)
        rhs = ca.Function("balance", [x, u, v], [spec.rate(y, p)])
        self.step = _step(rhs, parts, False, tangent).mapaccum(self.n)
        out = [y]
        if tangent:
            out.append(ca.jacobian(y, ca.vertcat(x, v)).T)
        self.observe = ca.Function("read", [x, u, v], out)

    def run(self, p):
        """Return predictions and either total derivatives or dense audit samples."""
        v = self.spec.check(p)
        if (
            self.spec.link == "odds"
            and np.any(self.initials >= self.spec.maximum + v["margin"])
        ) or (self.spec.link != "linear" and np.any(self.initials <= 0)):
            raise ValueError("Incompatible measured start")
        theta = np.broadcast_to(p[:, None], (self.np, self.n))
        out = self.step(self.start, *self.args, theta)
        left, right = self.args[-2:]
        if self.tangent:
            joint = np.asarray(out)
            y, grad = self.observe(joint[:1], right, theta)
            d = np.asarray(grad)
            dy = (d[0] * joint[1:] + d[1:]).T
            return np.asarray(y), dy[None, :, :]
        z = np.asarray(out[1])
        grid = np.arange(1, self.parts + 1) / self.parts
        args = (left[:, :, None] + (right - left)[:, :, None] * grid).reshape(3, -1)
        theta = np.broadcast_to(p[:, None], (self.np, z.size))
        y = np.asarray(self.observe(z, args, theta))
        return y[:, self.parts - 1 :: self.parts], np.vstack((y, z))


def replay(b: Brief, spec: Link, mesh: integrate.Mesh, p: np.ndarray):
    """Apply the same absolute and RMS mesh-disagreement limits as in flow fits."""
    spec.check(p)
    try:
        series = []
        for parts in (integrate.CHECK, integrate.FINE):
            y, trace = Solver(b, spec, mesh, parts).run(p)
            if not np.isfinite(trace).all() or np.max(np.abs(trace)) > 1e6:
                return None, {"issues": ["nonfinite_or_unbounded"]}
            if (mesh.domains[0] == "positive" and np.min(trace[0]) <= 0) or (
                mesh.domains[0] == "nonnegative" and np.min(trace[0]) < 0
            ):
                return None, {"issues": ["outside output domain"]}
            series.append(y)
    except ValueError as err:
        if str(err) != "Incompatible measured start":
            raise
        return None, {"issues": ["outside readout domain"]}
    diff = (series[0] - series[1]) * mesh.weight[:, None]
    rms, worst = float(np.mean(diff**2) ** 0.5), float(np.max(abs(diff)))
    issues = ["mesh discrepancy"] if rms > 1e-3 or worst > 1e-2 else []
    return series[1], {"issues": issues, "mesh_rms": rms, "mesh_max": worst}


def simulate(brief: Brief, settings: dict, record: dict, q: dict):
    issue.schedule_only(brief, [q])
    if record["result"]["issues"]:
        raise ValueError("Unqualified observation model")
    spec = Link.restore(brief, record["option"]["readout"])
    mesh = integrate.Mesh.build(brief, settings, [q])
    y, check = replay(brief, spec, mesh, np.array(record["result"]["theta"]))
    if check["issues"]:
        return None, check
    return mesh.outputs(y, [q], brief.task.names("targets"))[0], check
