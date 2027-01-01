"""Two baselines with hidden states: their settings, models and forecasts.

Training needs JAX and is in ``hidden_training``. Everything here needs numpy and scipy
only, so whoever repeats a forecast needs nothing else.

Both models have the measured outputs as their first states and hidden states after
them. Inputs are linear between the samples, as in every other model:

    dx/dt = rate(x, u(t)) / time_unit,    x(0) = (first reading, encoder(first reading))

* ``sindy_autoencoder`` has sparse equations, polynomials of degree two in the states
  and the inputs. Its encoder reads a window of past outputs, which are at rest at the
  first reading before an event. A forecast starts exactly at the first reading.
* ``latent_ode`` has one network for all rates, and an encoder of the first outputs and
  inputs. An output that has to be positive is a softplus of its state, which is almost
  the same as no link as long as the output is some training SDs above zero.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from types import ModuleType

import numpy as np
from pydantic import Field
from scipy.integrate import solve_ivp

from autoformalism.baselines.latent_ode import Arrays
from autoformalism.data import Trajectory
from autoformalism.fitting import FitConfig
from autoformalism.fitting.simulation import ProcessorDeadline
from autoformalism.schemas.base import StrictSchema

SMALLEST = 1e-12  # training SDs, where the inverse of the softplus is cut


class AutoencoderSettings(StrictSchema):
    """Settings of the SINDy autoencoder, with the values of the reactor study."""

    latent_dimensions: tuple[int, ...] = Field(default=(2, 3, 4), min_length=1)
    delays: tuple[int, ...] = Field(default=(5, 10, 20), min_length=1)
    widths: tuple[int, ...] = Field(default=(64, 32), min_length=1)
    weight_reconstruction: float = Field(default=0.3, ge=0)
    weight_dh: float = Field(default=1e-3, ge=0)
    weight_dz: float = Field(default=1e-3, ge=0)
    weight_first_coordinate: float = Field(default=1e-2, ge=0)
    weight_consistency: float = Field(default=0.1, ge=0)
    weight_l1: float = Field(default=1e-5, ge=0)
    learning_rate: float = Field(default=1e-3, gt=0)
    batch_size: int = Field(default=32, ge=1)
    epochs: int = Field(default=300, ge=1)
    thresholds: tuple[float, ...] = Field(default=(0.1, 0.03, 0.01), min_length=1)
    threshold_every: int = Field(default=100, ge=1)
    refinement_epochs: int = Field(default=100, ge=1)
    evaluate_every: int = Field(default=10, ge=1)
    initial_coefficient: float = 0.0
    initial_scale: float = Field(default=1e-2, ge=0)
    consistency_clip: float = Field(default=500.0, gt=0)
    rk4_substeps: int = Field(default=2, ge=1, le=16)
    #: An event of the reactor study lasted 30 units of time. The thresholds and the
    #: weights of the two losses on rates depend on the unit.
    time_units_per_event: float = Field(default=30.0, gt=0)
    inputs_in_window: bool = False
    rollout_seconds: float = Field(default=60.0, gt=0)

    def choices(self, outputs: int) -> list[dict]:
        """All models of a search. A second output adds one latent dimension."""
        return [
            {"latent_dimension": d + outputs - 1, "delays": n, "threshold": t}
            for d in self.latent_dimensions
            for n in self.delays
            for t in self.thresholds
        ]


class LatentOdeSettings(StrictSchema):
    """Settings of the latent neural ODE, with the values of the reactor study."""

    latent_dimensions: tuple[int, ...] = Field(default=(2, 4, 8), min_length=1)
    width: int = Field(default=64, ge=4, le=512)
    depth: int = Field(default=2, ge=1, le=4)
    encoder_width: int = Field(default=32, ge=4, le=512)
    final_layer_scale: float = Field(default=0.1, gt=0, le=1)
    learning_rate: float = Field(default=1e-3, gt=0)
    iterations: int = Field(default=2000, ge=1)
    evaluate_every: int = Field(default=25, ge=1)
    gradient_clip: float = Field(default=1.0, gt=0)
    rk4_substeps: int = Field(default=2, ge=1, le=16)
    horizon_fraction_for_tau: float = Field(default=0.1, gt=0, le=1)
    rollout_seconds: float = Field(default=60.0, gt=0)

    def choices(self, outputs: int) -> list[dict]:
        """All models of a search; here the hidden states are counted alone."""
        return [{"latent_dimension": n} for n in self.latent_dimensions]


# ------------------------------------------------------------------------------- units
@dataclass(frozen=True)
class Scale:
    """The units of training, from the fitted events.

    Outputs are in SDs and zero at their mean. Inputs are zero at their mean and
    divided by their SD or by their largest deviation from the mean.
    """

    output_mean: np.ndarray
    output_sd: np.ndarray
    input_mean: np.ndarray
    input_size: np.ndarray
    time_unit: float
    positive: np.ndarray  # one Boolean per output

    @classmethod
    def of(
        cls,
        fitted: Arrays,
        time_unit: float,
        positive: Sequence[bool],
        *,
        largest_deviation: bool = False,
    ) -> Scale:
        outputs, inputs = (
            v.reshape(-1, v.shape[-1]) for v in (fitted.targets, fitted.inputs)
        )
        size = inputs.std(axis=0)
        if largest_deviation:
            size = np.abs(inputs - inputs.mean(axis=0)).max(axis=0)
        sd = outputs.std(axis=0)
        return cls(
            outputs.mean(axis=0),
            np.where(sd > 1e-12, sd, 1.0),
            inputs.mean(axis=0),
            np.where(size > 1e-12, size, 1.0),
            float(time_unit),
            np.array(positive, bool),
        )

    @classmethod
    def load(cls, saved: dict) -> Scale:
        found = {k: np.asarray(v) for k, v in saved.items()}
        return cls(**found | {"time_unit": float(saved["time_unit"])})

    def save(self) -> dict:
        return {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in asdict(self).items()
        }

    def _middle(self) -> np.ndarray:
        return _unlink(self.output_mean / self.output_sd, self.positive)

    def state(self, outputs: np.ndarray) -> np.ndarray:
        """The states that stand for measured outputs."""
        return _unlink(outputs / self.output_sd, self.positive) - self._middle()

    def output(self, states, xp: ModuleType = np):
        """Outputs in training SDs; ``xp`` is numpy or its copy in JAX."""
        states = states + self._middle()
        if not self.positive.any():
            return states
        return xp.where(self.positive, xp.logaddexp(states, 0.0), states)

    def input(self, inputs: np.ndarray) -> np.ndarray:
        return (inputs - self.input_mean) / self.input_size

    def inside(self, events: Arrays) -> tuple[np.ndarray, np.ndarray]:
        """Outputs as states, and inputs, both in the units of training."""
        return self.state(events.targets), self.input(events.inputs)


def _unlink(outputs: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """The inverse of the softplus for the positive outputs, and no change otherwise."""
    if not positive.any():
        return outputs
    above = np.maximum(outputs, SMALLEST)
    return np.where(positive, above + np.log(-np.expm1(-above)), outputs)


def spacing(events: Arrays) -> float:
    """The distance of two samples; the training steps need it to be the same."""
    steps = np.diff(events.time)
    if not np.allclose(steps, steps[0], rtol=1e-6, atol=0.0):
        raise ValueError("these baselines are trained on evenly spaced samples")
    return float(np.mean(steps))


# ------------------------------------------------------------------------------ models
def library(x: np.ndarray) -> np.ndarray:
    """One, every coordinate, and every product of two."""
    i, j = np.triu_indices(len(x))
    return np.concatenate([[1.0], x, x[i] * x[j]])


def elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def network(saved: Sequence[dict], x: np.ndarray, bend) -> np.ndarray:
    """A network of dense layers with a bend after each one but the last."""
    for layer in saved[:-1]:
        x = bend(layer["weight"] @ x + layer["bias"])
    return saved[-1]["weight"] @ x + saved[-1]["bias"]


class HiddenModel:
    """A saved model with hidden states."""

    def __init__(self, saved: dict) -> None:
        def arrays(part: str) -> list[dict]:
            return [{k: np.asarray(v) for k, v in p.items()} for p in saved[part]]

        self.method, self.scale = saved["method"], Scale.load(saved["scale"])
        self.targets, self.inputs = tuple(saved["targets"]), tuple(saved["inputs"])
        self.encoder = arrays("encoder")
        if self.method == "sindy_autoencoder":
            self.delays = int(saved["delays"])
            self.inputs_in_window = bool(saved["inputs_in_window"])
            self.coefficients = np.asarray(saved["coefficients"])
        else:
            self.dynamics = arrays("dynamics")

    def start(self, outputs: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        """All states at the first sample, from the first readings."""
        y, u = self.scale.state(outputs), self.scale.input(inputs)
        if self.method == "sindy_autoencoder":
            first = np.concatenate([y, u]) if self.inputs_in_window else y
            z = network(self.encoder, np.repeat(first, self.delays), elu)
            return np.concatenate([y, z[len(y) :]])
        return np.concatenate(
            [y, network(self.encoder, np.concatenate([y, u]), np.tanh)]
        )

    def rate(self, x: np.ndarray, inputs: np.ndarray) -> np.ndarray:
        """Change of the states per unit of the packet's time."""
        both = np.concatenate([x, self.scale.input(inputs)])
        if self.method == "sindy_autoencoder":
            found = library(both) @ self.coefficients
        else:
            found = network(self.dynamics, both, np.tanh)
        return found / self.scale.time_unit

    def curves(self, states: np.ndarray) -> dict[str, np.ndarray]:
        """The outputs in their own units from states (samples, states)."""
        found = self.scale.output(states[:, : len(self.targets)]) * self.scale.output_sd
        return {name: found[:, i] for i, name in enumerate(self.targets)}


def equations(saved: dict) -> dict[str, str]:
    """The equations of a SINDy autoencoder in the units of its training."""
    coefficients, names = np.asarray(saved["coefficients"]), list(saved["targets"])
    names += [f"z{i + 1}" for i in range(coefficients.shape[1] - len(names))]
    every = [*names, *saved["inputs"]]
    pairs = zip(*np.triu_indices(len(every)), strict=True)
    terms = ["1", *every, *(f"{every[i]}*{every[j]}" for i, j in pairs)]
    return {
        name: " ".join(
            f"{c:+.6g}*{term}" for c, term in zip(column, terms, strict=True) if c
        )
        or "0"
        for name, column in zip(names, coefficients.T, strict=True)
    }


def solve(
    model: HiddenModel,
    run: Trajectory,
    settings: FitConfig,
    deadline: ProcessorDeadline,
) -> dict[str, np.ndarray] | str:
    """The outputs of one run, solved from corner to corner of its inputs.

    It reads the first sample of the outputs and the inputs, nothing else. If it fails,
    the reason is returned.
    """
    time = np.asarray(run.time, float)
    supplied = {**run.external_inputs, **run.auxiliaries}
    u = np.stack([np.asarray(supplied[k], float) for k in model.inputs], -1)
    slopes = np.diff(u, axis=0) / np.diff(time)[:, None]
    bends = np.any(slopes[1:] != slopes[:-1], axis=1)
    corners = np.flatnonzero(np.concatenate([[True], bends, [True]]))
    first = np.array([run.targets[k][0] for k in model.targets], float)
    start = model.start(first, u[0])
    states = np.empty((len(time), len(start)))
    states[0] = start
    for a, b in pairwise(corners):

        def rate(t: float, x: np.ndarray, a: int = a) -> np.ndarray:
            if deadline.passed():
                raise TimeoutError
            return model.rate(x, u[a] + slopes[a] * (t - time[a]))

        try:
            with np.errstate(all="ignore"):
                done = solve_ivp(
                    rate,
                    (time[a], time[b]),
                    states[a],
                    t_eval=time[a : b + 1],
                    method=settings.integration_method,
                    rtol=settings.relative_tolerance,
                    atol=settings.absolute_tolerance,
                )
        except (ArithmeticError, ValueError) as error:
            return f"{type(error).__name__}: {error}"
        if not done.success:
            return str(done.message)
        states[a : b + 1] = done.y.T
    return model.curves(states)
