"""One deployment kernel across graph origins, with analytic RK4 sensitivities."""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import basis, flow_solve

from .graph import Model
from .public import Brief

TRAIN = 2
CHECK = 4
FINE = 8


def layout(brief: Brief) -> dict:
    """Bind all supplied channels and all observed initial conditions."""
    roles = brief.task.roles
    return {
        "targets": roles["targets"],
        "inputs": roles["external_inputs"],
        "auxiliaries": roles["auxiliaries"],
        "covariates": roles["fixed_covariates"],
    }


def settings(brief: Brief, rows: list[dict]) -> dict:
    """Normalize each public variable once using just the fitting events."""
    info = basis.settings(rows, layout(brief))
    by_name = {}
    for y in brief.task.domains:
        values = np.concatenate([r["targets"][y] for r in rows])
        by_name[y] = float(np.std(values))
        if not np.isfinite(by_name[y]) or by_name[y] <= 0:
            raise ValueError("Undefined fitting scale")
    return {
        "scale": info["scale"],
        "sd": by_name,
        "duration": info["duration"] / 60.0,
        "external": [brief.keys[k] for k in brief.u],
    }


@dataclass(frozen=True)
class Mesh:
    """Only public schedules are needed to construct a deployment mesh."""

    batch: flow_solve.Batch
    unit: np.ndarray
    weight: np.ndarray
    domains: tuple[str, ...]

    @classmethod
    def build(cls, brief: Brief, info: dict, requests: list[dict]) -> Mesh:
        names = brief.keys
        if (
            info["external"] != [names[k] for k in brief.u]
            or not info["duration"] > 0
            or not all(
                np.isfinite(s) and s > 0
                for m in ("scale", "sd")
                for s in info[m].values()
            )
        ):
            raise ValueError("Invalid deployment scale")
        batch = flow_solve.batch(layout(brief), info, requests)
        unit = np.array([info["scale"][names[k]] for k in brief.y])
        sd = np.array([info["sd"][names[k]] for k in brief.y])
        domains = tuple(brief.task.domains[names[k]] for k in brief.y)
        return cls(batch, unit, unit / sd, domains)

    def outputs(self, states: np.ndarray, requests: list[dict], names: list[str]):
        """Insert measured starts exactly, with no change to integrated samples."""
        if len(requests) != len(self.batch.sizes) or len(names) != len(self.unit):
            raise ValueError("Wrong event or channel count")
        pred = states[: len(self.unit)] * self.unit[:, None]
        parts = np.split(pred, np.cumsum(self.batch.sizes)[:-1], axis=1)
        return [
            {
                k: [r["initial"][k], *v.tolist()]
                for k, v in zip(names, segment, strict=True)
            }
            for segment, r in zip(parts, requests, strict=True)
        ]


@dataclass(frozen=True)
class Data:
    """Optional measured regressors for fitting exist outside the simulator."""

    info: dict
    mesh: Mesh
    prior: np.ndarray
    reference: np.ndarray

    @classmethod
    def prepare(cls, brief: Brief, rows: list[dict]) -> Data:
        info = settings(brief, rows)
        mesh = Mesh.build(brief, info, [inputs(r) for r in rows])

        def measured(section):
            ys = [
                np.concatenate([r["targets"][name][section] for r in rows])
                for name in brief.task.names("targets")
            ]
            return np.array(ys) / mesh.unit[:, None]

        return cls(info, mesh, measured(slice(None, -1)), measured(slice(1, None)))


def shape(name: str, x, width, lib=ca):
    """The admissible univariate factors are finite on all signed inputs."""
    if name == "level":
        return x
    if name == "sat":
        return x / (width + lib.fabs(x))
    if name == "hill":
        return x**2 / (x**2 + width**2)
    if name == "inhibit":
        return width**2 / (x**2 + width**2)
    if name == "sin":
        return lib.sin(x / width)
    if name == "tanh":
        return lib.tanh(x / width)
    if name == "log":
        return lib.arcsinh(x / width) if lib is np else lib.asinh(x / width)
    raise ValueError("Unknown process factor")


@dataclass(frozen=True)
class Field:
    """Parameters are process gains, widths, then shared hidden starts."""

    model: Model
    states: tuple[str, ...]
    supplied: tuple[str, ...]
    widths: dict[int, int]
    initials: dict[int, int]
    count: int
    rhs: ca.Function
    partial: ca.Function

    @classmethod
    def build(cls, brief: Brief, model: Model) -> Field:
        model.validate(brief)
        states = (*brief.y, *model.z)
        size = len(model.flows)
        widths, initials = {}, {}
        for i, f in enumerate(model.flows):
            if f.shape != "level":
                widths[i] = size
                size += 1
        for i, kind in enumerate(model.hidden, len(brief.y)):
            if kind != "zero":
                initials[i] = size
                size += 1
        x = ca.SX.sym("x", len(states))
        u = ca.SX.sym("u", len(brief.u))
        p = ca.SX.sym("p", size)
        # Integrate z-z(0). This also differentiates through fitted starts.
        coords = {
            k: x[i] + (p[initials[i]] if i in initials else 0)
            for i, k in enumerate(states)
        } | {k: u[i] for i, k in enumerate(brief.u)}
        rate = ca.SX.zeros(len(states))
        for i, f in enumerate(model.flows):
            v = p[i]
            if f.factors:
                first, *rest = f.factors
                w = p[widths[i]] if i in widths else 1.0
                v *= shape(f.shape, coords[first], w)
                for k in rest:
                    v *= coords[k]
            for end in f.effects:
                rate[states.index(end[1:])] += v if end[0] == "+" else -v
        slopes = ca.jacobian(rate, ca.vertcat(x, u))
        return cls(
            model,
            states,
            brief.u,
            widths,
            initials,
            size,
            ca.Function("rates", [x, u, p], [rate]),
            ca.Function("partials", [x, u, p], [ca.densify(ca.vec(slopes))]),
        )

    def starts(self, p: np.ndarray) -> np.ndarray:
        v = np.zeros(len(self.states))
        for i, index in self.initials.items():
            v[i] = p[index]
        return v

    def values(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        return x + self.starts(p)[:, None]

    def slopes(self, x, u, p) -> np.ndarray:
        """Return rate-by-source-by-knot partials, including sums and cancellation."""
        n = len(self.states)
        raw = self.partial(x, u, np.broadcast_to(p[:, None], (self.count, x.shape[1])))
        return np.asarray(raw).reshape(n + len(self.supplied), n, -1).transpose(1, 0, 2)


class Integrator:
    """Batched simulation without observed output resets at deployment."""

    def __init__(self, field: Field, mesh: Mesh, parts: int, *, tangent=False):
        data = mesh.batch
        self.nx = len(field.states)
        self.size = field.count
        self.ny = len(mesh.unit)
        self.n = len(data.delta)
        self.args = data.args(self.nx)
        self.tangent = tangent
        self.start = np.zeros(self.nx * (1 + self.size if tangent else 1))
        self.step = flow_solve._step(field.rhs, parts, False, tangent)
        self.kernel = self.step.mapaccum(self.n)

    def run(self, p):
        args = np.broadcast_to(p[:, None], (self.size, self.n))
        out = self.kernel(self.start, *self.args, args)
        if not self.tangent:
            return np.asarray(out[0]), np.asarray(out[1])
        return self.unpack(out)

    def unpack(self, out):
        z = np.asarray(out)
        slopes = z[self.nx :].reshape(self.size, self.nx, self.n)
        return z[: self.nx], slopes.transpose(1, 2, 0)


def local_kernel(sim: Integrator, fitting: Data):
    """Fit interval changes while carrying unobserved states through a whole run."""
    if not sim.tangent:
        raise ValueError("Training-only tangent required")
    joint = ca.SX.sym("joint", sim.start.size)
    measured = ca.SX.sym("left_target", sim.ny)
    args = [ca.SX.sym(f"arg{i}", sim.step.size1_in(i)) for i in range(1, 7)]
    dz = ca.reshape(joint[sim.nx :], sim.nx, sim.size)
    lhs = ca.vertcat(measured, joint[sim.ny : sim.nx])
    sens = ca.vertcat(ca.SX.zeros(sim.ny, sim.size), dz[sim.ny :, :])
    result = sim.step(ca.vertcat(lhs, ca.vec(sens)), *args)
    local = ca.Function("initialize", [joint, measured, *args], [result]).mapaccum(
        sim.n
    )

    def run(p):
        params = np.broadcast_to(p[:, None], (sim.size, sim.n))
        return sim.unpack(local(sim.start, fitting.prior, *sim.args, params))

    return run


def domain_errors(field: Field, mesh: Mesh, x: np.ndarray, p: np.ndarray) -> list[str]:
    """Dense numerical checks. They do not certify the unobserved continuum."""
    v = field.values(x, p)
    if not np.isfinite(v).all() or np.max(np.abs(v)) > 1e6:
        return ["nonfinite_or_unbounded"]
    failures = []
    for i, kind in enumerate((*mesh.domains, *field.model.hidden)):
        if (kind == "positive" and np.any(v[i] <= 0)) or (
            kind in ("stock", "nonnegative") and np.any(v[i] < 0)
        ):
            failures.append(f"domain {field.states[i]}")
    return failures
