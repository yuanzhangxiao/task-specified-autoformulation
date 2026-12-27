"""Fit the state-space baseline on whole rollouts and choose its latent size by folds.

Everything is learned from the fitting events of one subset: the scales, the parameters
and the latent size. The loss is the benchmark's own error, the mean squared error after
time zero over the variance of the fitting events, with a small ridge penalty.

A nonlinear fit starts from the best linear model of the same size, to which tanh layers
of almost no effect are added. Both stages use Levenberg-Marquardt on the open-loop
rollout, first on a short horizon and then on longer ones. Of several random starts the
one with the smallest training loss is kept. Omitted events decide the latent size only.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from scripts.state_space_baseline.model import Layout, simulate

HORIZON = 60.0  # every run lasts this many scaled time units
SLOWEST = 0.01  # decay rate of a model that had to be stabilized


@dataclass(frozen=True)
class Settings:
    """Everything that is fixed before a fit. The same for every data set."""

    latent: tuple[int, ...] = (0, 1, 2, 3)
    folds: int = 4
    starts: int = 2
    hidden: int = 16
    readout: int = 8
    ridge: float = 1e-6
    refine: int = 1  # Runge-Kutta steps per knot interval while fitting
    linear_horizons: tuple[tuple[float, int], ...] = ((1 / 6, 15), (1 / 2, 10), (1, 40))
    horizons: tuple[tuple[float, int], ...] = ((1 / 4, 20), (1 / 2, 20), (1, 60))
    gain: float = 1e-4  # smaller relative gains count as no progress
    patience: int = 3
    seed: int = 20261226


@dataclass(frozen=True)
class Events:
    """Whole runs on one clock: public inputs and measured outputs."""

    names: tuple[str, ...]
    time: np.ndarray
    inputs: np.ndarray  # events, inputs, knots
    outputs: np.ndarray  # events, outputs, knots
    channels: tuple[str, ...]
    domains: tuple[str, ...]

    @classmethod
    def from_rows(cls, rows: Sequence[dict], domains: dict[str, str]) -> Events:
        """Clean public training rows. All of them need the same clock."""
        clock = np.asarray(rows[0]["time"], float)
        if any("observed" in r or r["time"] != rows[0]["time"] for r in rows):
            raise ValueError("the baseline needs complete readings on one clock")
        inputs = sorted(rows[0]["external_inputs"])
        return cls(
            tuple(r["trajectory_id"] for r in rows),
            clock,
            np.array([[r["external_inputs"][k] for k in inputs] for r in rows], float),
            np.array([[r["targets"][k] for k in domains] for r in rows], float),
            tuple(domains),
            tuple(domains.values()),
        )

    def take(self, chosen: Sequence[int]) -> Events:
        chosen = list(chosen)
        return replace(
            self,
            names=tuple(self.names[i] for i in chosen),
            inputs=self.inputs[chosen],
            outputs=self.outputs[chosen],
        )

    @property
    def steps(self) -> np.ndarray:
        return np.diff(self.time) / (self.time[-1] - self.time[0]) * HORIZON


@dataclass(frozen=True)
class Scaling:
    """Coordinates of the model, from the fitting events alone.

    An output with a value constraint and positive readings is a softplus function of
    its coordinate, so no forecast can break the constraint. Far below one SD it is
    exponential and far above linear, so a wrong coordinate cannot make it explode.
    In the nonlinear model every input enters twice, in standard units and as an inverse
    hyperbolic sine, which is nearly linear for a narrow command and logarithmic for one
    that spans decades.
    """

    kept: np.ndarray  # outputs that the link keeps positive
    middle: np.ndarray
    spread: np.ndarray
    sd: np.ndarray  # the error scale: population SD of the outputs with their starts
    input_middle: np.ndarray
    input_spread: np.ndarray
    reference: np.ndarray
    bent: bool

    @classmethod
    def fit(cls, events: Events, linear: bool) -> Scaling:
        y, u = events.outputs, events.inputs
        sd = np.maximum(y.std(axis=(0, 2)), 1e-300)
        kept = np.array(
            [
                not linear and d != "unspecified" and bool(np.all(y[:, i] > 0))
                for i, d in enumerate(events.domains)
            ]
        )
        o, reference = cls._link(kept, sd, y), np.ones(u.shape[1])
        for i in range(u.shape[1]):
            size = np.abs(u[:, i][u[:, i] != 0])
            reference[i] = np.quantile(size, 0.05) if len(size) else 1.0
        raw = cls._raw(u.transpose(0, 2, 1).reshape(-1, u.shape[1]), reference, linear)
        return cls(
            kept,
            o.mean(axis=(0, 2)),
            np.maximum(o.std(axis=(0, 2)), 1e-12),
            sd,
            raw.mean(axis=0),
            np.maximum(raw.std(axis=0), 1e-12),
            reference,
            not linear,
        )

    @staticmethod
    def _link(kept: np.ndarray, sd: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Coordinates of outputs, (events, outputs, knots): the inverse softplus."""
        out = np.array(y, float) / sd[:, None]
        out[:, kept] += np.log(-np.expm1(-out[:, kept]))
        return out

    @staticmethod
    def _raw(u: np.ndarray, reference: np.ndarray, linear: bool) -> np.ndarray:
        return u if linear else np.concatenate([u, np.arcsinh(u / reference)], axis=1)

    def features(self, u: np.ndarray) -> np.ndarray:
        """Input features at one moment, (events, features), from raw input values."""
        raw = self._raw(u, self.reference, not self.bent)
        return (raw - self.input_middle) / self.input_spread

    def start(self, y0: np.ndarray) -> np.ndarray:
        """Scaled outputs of the observed starts, (events, outputs)."""
        if np.any(y0[:, self.kept] <= 0):
            raise ValueError("a start breaks the value constraint of its output")
        o = self._link(self.kept, self.sd, y0[:, :, None])[:, :, 0]
        return (o - self.middle) / self.spread

    def physical(self, o: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Outputs in their own units and their derivative by the scaled ones."""
        y = self.middle[:, None] + self.spread[:, None] * o
        slope = np.broadcast_to((self.spread * self.sd)[:, None], o.shape).copy()
        slope[:, self.kept] *= np.exp(-np.logaddexp(0.0, -y[:, self.kept]))
        y[:, self.kept] = np.logaddexp(0.0, y[:, self.kept])
        return y * self.sd[:, None], slope


@dataclass
class Effort:
    """What a fit has cost. Nothing is left out, also not from rejected steps."""

    iterations: int = 0
    passes: int = 0  # rollouts of all fitting events
    sensitivity_passes: int = 0
    diverged: int = 0
    seconds: float = 0.0  # wall clock, which other jobs on the machine lengthen
    cpu_seconds: float = 0.0

    def add(self, other: Effort) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass(frozen=True)
class Model:
    """One fitted model with everything a forecast needs."""

    layout: Layout
    parameters: np.ndarray
    scaling: Scaling
    loss: float
    refine: int
    effort: Effort = field(default_factory=Effort)


# ---------------------------------------------------------------------------- fitting
class _Problem:
    """Loss and normal equations of one model layout on one set of fitting events."""

    def __init__(self, layout, scaling, events, settings, effort):
        self.layout, self.scaling, self.effort = layout, scaling, effort
        self.events, self.settings = events, settings
        self.start = scaling.start(events.outputs[:, :, 0])

    def __call__(self, p: np.ndarray, knots: int, sensitive: bool):
        e, s = self.events, self.settings
        self.effort.passes += not sensitive
        self.effort.sensitivity_passes += sensitive
        found = simulate(
            self.layout,
            p,
            self.start,
            e.inputs[:, :, :knots],
            e.steps[: knots - 1],
            self.scaling.features,
            s.refine,
            sensitive,
        )
        if found is None:
            self.effort.diverged += 1
            return (np.inf, None, None) if sensitive else np.inf
        o, slopes = found if sensitive else (found, None)
        with np.errstate(over="ignore", invalid="ignore"):
            y, slope = self.scaling.physical(o)
            weight = 1.0 / np.sqrt(len(y) * self.layout.outputs * (knots - 1))
            scale = weight / self.scaling.sd[:, None]
            gap = ((y - e.outputs[:, :, :knots]) * scale)[:, :, 1:].ravel()
            loss = float(gap @ gap + s.ridge * (p @ p))
        if not np.isfinite(loss):
            self.effort.diverged += 1
            return (np.inf, None, None) if sensitive else np.inf
        if not sensitive:
            return loss
        j = (slopes * (slope * scale)[..., None])[:, :, 1:].reshape(-1, len(p))
        return loss, j.T @ j + s.ridge * np.eye(len(p)), j.T @ gap + s.ridge * p


def _stable(m: Layout, p: np.ndarray) -> np.ndarray:
    """The same model with its linear part shifted until every mode decays.

    The tanh layers are bounded, so such a model cannot diverge.
    """
    out, place = p.copy(), m.blocks["A"][0]
    a = m.get(p, "A")
    fastest = float(np.linalg.eigvals(a).real.max())
    shift = max(fastest + SLOWEST, 0.0) * np.eye(m.states)
    out[place] = (a - shift).ravel()
    return out


def _descend(problem: _Problem, p: np.ndarray, knots: int, limit: int):
    """Levenberg-Marquardt with multiplicative damping; returns parameters and loss.

    A model that was fitted on a shorter horizon can diverge on this one. It is then
    stabilized once before the descent.
    """
    settings, damping, still = problem.settings, 1e-2, 0
    loss, h, g = problem(p, knots, True)
    if h is None:
        p = _stable(problem.layout, p)
        loss, h, g = problem(p, knots, True)
    for _ in range(limit):
        if h is None:
            break
        problem.effort.iterations += 1
        for _ in range(8):
            damped = h + damping * np.diag(np.diag(h) + 1e-12)
            trial = p - np.linalg.solve(damped, g)
            other = problem(trial, knots, False)
            if other < loss:
                break
            damping *= 4
        else:
            break
        gain, p = (loss - other) / loss, trial
        damping = max(damping / 5, 1e-10)
        loss, h, g = problem(p, knots, True)
        still = still + 1 if gain < settings.gain else 0
        if still >= settings.patience:
            break
    return p, loss


def _linear_start(m: Layout, random: np.random.Generator) -> np.ndarray:
    """Slow and fast decays with weak random coupling."""
    p = np.zeros(m.size)
    a = 0.1 * random.standard_normal((m.states, m.states))
    decay = np.exp(random.uniform(np.log(0.03), np.log(2.0), m.states))
    a[np.diag_indices(m.states)] = -decay
    p[m.blocks["A"][0]] = a.ravel()
    p[m.blocks["B"][0]] = 0.3 * random.standard_normal(m.states * m.features)
    p[m.blocks["D"][0]] = 0.1 * random.standard_normal(m.outputs * m.latent)
    return p


def _grown(small: Layout, p: np.ndarray, m: Layout, random) -> np.ndarray:
    """The linear model inside a larger layout, with tanh layers of almost no effect."""
    out = np.zeros(m.size)
    for name in ("A", "B", "c", "z0", "D", "E"):
        out[m.blocks[name][0]] = p[small.blocks[name][0]]
    for name, size in (("V", 0.5), ("H", 0.5), ("W", 0.01), ("G", 0.01)):
        place, shape = m.blocks[name]
        out[place] = size * random.standard_normal(int(np.prod(shape)))
    for name in ("b", "g"):
        place, shape = m.blocks[name]
        out[place] = random.uniform(-1, 1, int(np.prod(shape)))
    return out


def fit(
    events: Events, latent: int, start: int, settings: Settings, linear: bool = False
) -> Model:
    """One fit from one random start on the given fitting events."""
    began, effort = (time.perf_counter(), time.process_time()), Effort()
    random = np.random.default_rng([settings.seed, latent, start])
    scaling = Scaling.fit(events, linear)
    outputs, inputs = events.outputs.shape[1], events.inputs.shape[1]
    features = inputs if linear else 2 * inputs
    small = Layout(outputs, latent, features, 0, 0)
    stages = [(small, settings.linear_horizons)]
    if not linear:
        whole = Layout(outputs, latent, features, settings.hidden, settings.readout)
        stages.append((whole, settings.horizons))
    p, loss, knots = _linear_start(small, random), np.inf, len(events.time)
    for layout, horizons in stages:
        if layout is not small:
            p = _grown(small, p, layout, random)
        problem = _Problem(layout, scaling, events, settings, effort)
        for share, limit in horizons:
            p, loss = _descend(problem, p, 1 + round(share * (knots - 1)), limit)
    effort.seconds = time.perf_counter() - began[0]
    effort.cpu_seconds = time.process_time() - began[1]
    return Model(layout, p, scaling, loss, settings.refine, effort)


def rollout(model: Model, events: Events, refine: int | None = None) -> np.ndarray:
    """Forecasts, (events, outputs, knots), from starts and inputs only.

    An event that diverges holds infinities. Its start is the observed one, exactly.
    """
    out = np.full(events.outputs.shape, np.inf)
    for i in range(len(events.names)):
        y0 = events.outputs[[i], :, 0]
        o = simulate(
            model.layout,
            model.parameters,
            model.scaling.start(y0),
            events.inputs[[i]],
            events.steps,
            model.scaling.features,
            refine or model.refine,
        )
        if o is not None:
            out[i] = model.scaling.physical(o)[0][0]
        out[i, :, 0] = y0
    return out


def errors(forecast: np.ndarray, events: Events, sd: np.ndarray) -> np.ndarray:
    """Error of every event: mean over outputs of the normalized squared error."""
    with np.errstate(over="ignore", invalid="ignore"):
        gap = (forecast - events.outputs)[:, :, 1:] / sd[:, None]
        found = np.mean(gap**2, axis=(1, 2))
    return np.where(np.isfinite(found), found, np.inf)
