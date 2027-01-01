"""Training of the two baselines with hidden states, compiled with JAX.

``autoencoder`` is the SINDy autoencoder (Champion, Lusch, Kutz and Brunton, PNAS 2019)
on time-delay coordinates of the measured outputs (Bakarji, Champion, Kutz and Brunton,
Proc. R. Soc. A 2023). ``latent_ode`` is a neural differential equation with hidden
states. Both train on the fitted events of a packet and are judged by free forecasts of
its held-out events. Neither reads the text of the task.

They are the methods that the reactor study ran in PyTorch, with the same losses, steps
and settings. There every small operation goes through Python. Here a whole pass over
the data is one compiled program, so a search fits into the common budget.

Each of them yields a :class:`Block` after every finished piece of training. A block
that was judged holds the error of its forecasts and, if that is finite, the weights.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from autoformalism.baselines.latent_ode import Arrays
from autoformalism.expansion_baselines.hidden import (
    AutoencoderSettings,
    LatentOdeSettings,
    Scale,
    spacing,
)

jax.config.update("jax_enable_x64", True)

Weights = Any  # a tree of arrays


@dataclass(frozen=True)
class Block:
    """A finished piece of training, and what its model is worth if it was judged."""

    step: int  # epochs or iterations so far
    error: float | None = None  # of free forecasts of the held-out events
    weights: Weights = None
    note: dict | None = None


# ------------------------------------------------------------------------- common parts
def layers(weights: Weights, x: jax.Array, bend: Callable) -> jax.Array:
    """A network of dense layers with a bend after each one but the last."""
    for weight, bias in weights[:-1]:
        x = bend(x @ weight.T + bias)
    weight, bias = weights[-1]
    return x @ weight.T + bias


def runge_kutta(rate: Callable, x, left, right, step: float):
    """One classical step; the inputs are linear between its ends."""
    middle = 0.5 * (left + right)
    a = rate(x, left)
    b = rate(x + 0.5 * step * a, middle)
    c = rate(x + 0.5 * step * b, middle)
    d = rate(x + step * c, right)
    return x + step / 6 * (a + 2 * b + 2 * c + d)


def rollout(rate: Callable, start, inputs, step: float, substeps: int) -> jax.Array:
    """States at all samples, time first; ``inputs`` are (time, events, channels)."""

    def advance(x, ends):
        left, right = ends
        change = (right - left) / substeps
        for k in range(substeps):
            x = runge_kutta(
                rate, x, left + k * change, left + (k + 1) * change, step / substeps
            )
        return x, x

    _, later = lax.scan(advance, start, (inputs[:-1], inputs[1:]))
    return jnp.concatenate([start[None], later])


def adam_start(weights: Weights) -> tuple:
    """Weights with Adam's two averages and its count of steps."""
    zero = jax.tree.map(jnp.zeros_like, weights)
    return weights, zero, zero, jnp.zeros((), int)


def adam(state: tuple, slope: Weights, rate: float) -> tuple:
    """One step of Adam with its usual constants."""
    weights, first, second, count = state
    count = count + 1
    first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, slope)
    second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, second, slope)
    one, two = 1 - 0.9**count, 1 - 0.999**count
    weights = jax.tree.map(
        lambda w, m, v: w - rate * (m / one) / (jnp.sqrt(v / two) + 1e-8),
        weights,
        first,
        second,
    )
    return weights, first, second, count


def _time_first(values: np.ndarray) -> jax.Array:
    return jnp.asarray(np.moveaxis(values, 1, 0))


# ---------------------------------------------------------------- the SINDy autoencoder
def library(x: jax.Array) -> jax.Array:
    """One, every coordinate, and every product of two."""
    i, j = np.triu_indices(x.shape[-1])
    ones = jnp.ones((*x.shape[:-1], 1))
    return jnp.concatenate([ones, x, x[..., i] * x[..., j]], -1)


def windows(values: np.ndarray, delays: int, before: np.ndarray) -> np.ndarray:
    """The last ``delays`` samples at every sample, the newest first.

    ``values`` are (events, samples, channels), and ``before`` (events, 1, channels)
    stands in for the samples before the first. The result is (all samples, channels *
    delays), one channel after the other.
    """
    _, samples, channels = values.shape
    padded = np.concatenate([np.repeat(before, delays - 1, axis=1), values], axis=1)
    back = np.arange(samples)[:, None] + delays - 1 - np.arange(delays)[None]
    return np.moveaxis(padded[:, back], 3, 2).reshape(-1, channels * delays)


def following(values: np.ndarray, delays: int) -> tuple[np.ndarray, np.ndarray]:
    """The next ``delays`` samples from every sample on, and whether they exist.

    The results are (delays, all samples, channels) and (delays, all samples).
    """
    events, samples, channels = values.shape
    ahead = np.arange(samples)[None] + np.arange(delays)[:, None]
    there = np.broadcast_to((ahead < samples)[:, None], (delays, events, samples))
    found = values[:, np.minimum(ahead, samples - 1)]
    return (
        np.moveaxis(found, 1, 0).reshape(delays, -1, channels),
        there.reshape(delays, -1),
    )


def autoencoder_samples(y: np.ndarray, u: np.ndarray, step: float, delays: int) -> dict:
    """What the losses read at every sample of every event.

    Before an event the outputs are taken to be at rest at their first reading.
    """
    slope = np.gradient(y, step, axis=1)
    later, there = following(y, delays)
    return {
        "window": jnp.asarray(windows(y, delays, y[:, :1])),
        "slope": jnp.asarray(windows(slope, delays, np.zeros_like(y[:, :1]))),
        "input": jnp.asarray(u.reshape(-1, u.shape[-1])),
        "input_window": jnp.asarray(windows(u, delays, u[:, :1])),
        "input_slope": jnp.asarray(
            windows(np.gradient(u, step, axis=1), delays, np.zeros_like(u[:, :1]))
        ),
        "later": jnp.asarray(later),
        "later_input": jnp.asarray(following(u, delays)[0]),
        "there": jnp.asarray(there, float),
    }


def autoencoder_losses(
    weights: Weights,
    mask: jax.Array,
    batch: dict,
    step: float,
    clip: float,
    inputs_too: bool,
) -> dict[str, jax.Array]:
    """The five errors of equation 15 of Bakarji et al. for every sample of a batch."""
    xi = weights["coefficients"] * mask
    outputs = batch["later"].shape[-1]

    def rate(z, u):
        return library(jnp.concatenate([z, u], -1)) @ xi

    def through(part, x, dx):
        """A network's value and its rate; it can read the inputs' window as well."""
        if inputs_too:
            x = jnp.concatenate([x, batch["input_window"]], -1)
            dx = jnp.concatenate([dx, batch["input_slope"]], -1)
        return jax.jvp(partial(layers, weights[part], bend=jax.nn.elu), (x,), (dx,))

    def advance(z, ends):
        z = jnp.clip(runge_kutta(rate, z, *ends, step), -clip, clip)
        return z, z[:, :outputs]

    z, dz_chain = through("encoder", batch["window"], batch["slope"])
    dz = rate(z, batch["input"])
    window, slope = through("decoder", z, dz)
    ends = (batch["later_input"][:-1], batch["later_input"][1:])
    _, ahead = lax.scan(advance, z, ends)
    ahead = jnp.concatenate([z[None, :, :outputs], ahead])
    apart = jnp.mean((ahead - batch["later"]) ** 2, -1) * batch["there"]
    return {
        "reconstruction": jnp.mean((batch["window"] - window) ** 2, -1),
        "dh": jnp.mean((batch["slope"] - slope) ** 2, -1),
        "dz": jnp.mean((dz_chain - dz) ** 2, -1),
        "first_coordinate": apart[0],
        "consistency": apart.sum(0) / batch["there"].sum(0),
    }


def _xavier(sizes: list[int], rng: np.random.Generator) -> Weights:
    bound = [np.sqrt(6 / (a + b)) for a, b in pairwise(sizes)]
    return [
        (jnp.asarray(rng.uniform(-limit, limit, (b, a))), jnp.zeros(b))
        for limit, (a, b) in zip(bound, pairwise(sizes), strict=True)
    ]


def autoencoder(
    fitted: Arrays,
    held: Arrays,
    scale: Scale,
    choice: dict,
    seed: int,
    settings: AutoencoderSettings,
) -> Iterator[Block]:
    """Train one latent dimension, window length and threshold.

    First with the penalty and with coefficients set to zero for good if they are below
    the threshold, then without both. Only models of this second phase are judged.
    """
    delays, latent = choice["delays"], choice["latent_dimension"]
    rng = np.random.default_rng([seed, latent, delays])
    step = spacing(fitted) / scale.time_unit
    (y, u), (held_y, held_u) = scale.inside(fitted), scale.inside(held)
    samples, outputs = autoencoder_samples(y, u, step, delays), y.shape[-1]
    count, size = len(samples["input"]), settings.batch_size
    more = u.shape[-1] * delays if settings.inputs_in_window else 0
    terms = library(jnp.zeros(latent + u.shape[-1])).shape[0]
    weights = {
        "encoder": _xavier([outputs * delays + more, *settings.widths, latent], rng),
        "decoder": _xavier(
            [latent + more, *settings.widths[::-1], outputs * delays], rng
        ),
        "coefficients": jnp.asarray(
            settings.initial_coefficient
            + settings.initial_scale * rng.standard_normal((terms, latent))
        ),
    }
    importance = {
        "reconstruction": settings.weight_reconstruction,
        "dh": settings.weight_dh,
        "dz": settings.weight_dz,
        "first_coordinate": settings.weight_first_coordinate,
        "consistency": settings.weight_consistency,
    }

    def total(weights, mask, batch, share, penalty):
        found = autoencoder_losses(
            weights,
            mask,
            batch,
            step,
            settings.consistency_clip,
            settings.inputs_in_window,
        )
        error = sum(importance[k] * (share * v).sum() for k, v in found.items())
        size = jnp.mean(jnp.abs(weights["coefficients"] * mask))
        return error / share.sum() + penalty * size

    @jax.jit
    def epoch(state, mask, order, share, penalty):
        """One pass over all samples in a given order; the mean loss."""

        def learn(state, part):
            index, share = part
            batch = {
                k: v[:, index] if k.startswith(("later", "there")) else v[index]
                for k, v in samples.items()
            }
            loss, slope = jax.value_and_grad(total)(
                state[0], mask, batch, share, penalty
            )
            weights, *rest = adam(state, slope, settings.learning_rate)
            weights = weights | {"coefficients": weights["coefficients"] * mask}
            return (weights, *rest), loss

        state, losses = lax.scan(learn, state, (order, share))
        return state, jnp.average(losses, weights=share.sum(1))

    @jax.jit
    def judge(weights, mask):
        xi = weights["coefficients"] * mask
        first = held_y[:, 0]
        if settings.inputs_in_window:
            first = np.concatenate([first, held_u[:, 0]], -1)
        first = jnp.repeat(first, delays, axis=-1)
        z = layers(weights["encoder"], first, jax.nn.elu)
        z = z.at[:, :outputs].set(held_y[:, 0])
        found = rollout(
            lambda z, u: library(jnp.concatenate([z, u], -1)) @ xi,
            z,
            _time_first(held_u),
            step,
            settings.rk4_substeps,
        )
        return jnp.mean((found[:, :, :outputs] - _time_first(held_y)) ** 2)

    state, mask = adam_start(weights), jnp.ones((terms, latent))
    batches = -(-count // size)
    share = np.ones(batches * size)
    share[count:] = 0.0  # the last batch is smaller
    share = jnp.asarray(share.reshape(batches, size))
    end = settings.epochs + settings.refinement_epochs
    for number in range(1, end + 1):
        refining = number > settings.epochs
        order = np.zeros(batches * size, int)
        order[:count] = rng.permutation(count)
        penalty = 0.0 if refining else settings.weight_l1
        state, loss = epoch(
            state, mask, jnp.asarray(order.reshape(batches, size)), share, penalty
        )
        if not np.isfinite(loss):
            yield Block(number, note={"diverged": True})
            return
        if not refining and number % settings.threshold_every == 0:
            large = jnp.abs(state[0]["coefficients"]) >= choice["threshold"]
            mask = mask * large
            kept = state[0] | {"coefficients": state[0]["coefficients"] * mask}
            state = (kept, *state[1:])
        if number % settings.evaluate_every == 0 or number == end:
            note = {"loss": float(loss), "kept_terms": int(mask.sum())}
            if number < settings.epochs:
                yield Block(number, note=note)
                continue
            error, weights = float(judge(state[0], mask)), None
            if np.isfinite(error):
                weights = {
                    "encoder": state[0]["encoder"],
                    "coefficients": state[0]["coefficients"] * mask,
                }
            yield Block(number, error, weights, note)


# ----------------------------------------------------------------------- the latent ODE
def _uniform(sizes: list[int], rng: np.random.Generator, last: float = 1.0) -> Weights:
    """PyTorch's usual start of dense layers; the last layer can start smaller."""
    found = []
    for a, b in pairwise(sizes):
        limit = 1 / np.sqrt(a)
        found.append(
            [rng.uniform(-limit, limit, (b, a)), rng.uniform(-limit, limit, b)]
        )
    found[-1] = [last * part for part in found[-1]]
    return [(jnp.asarray(w), jnp.asarray(b)) for w, b in found]


def latent_ode_curves(
    weights: Weights, scale: Scale, y: jax.Array, u: jax.Array, step: float, n: int
) -> jax.Array:
    """Outputs in training SDs at all samples, time first, from the first reading."""
    outputs = y.shape[-1]

    def rate(x, u):
        return layers(weights["dynamics"], jnp.concatenate([x, u], -1), jnp.tanh)

    first = jnp.concatenate([y[:, 0], u[:, 0]], -1)
    hidden = layers(weights["encoder"], first, jnp.tanh)
    start = jnp.concatenate([y[:, 0], hidden], -1)
    found = rollout(rate, start, jnp.moveaxis(u, 1, 0), step, n)
    return scale.output(found[:, :, :outputs], jnp)


def latent_ode(
    fitted: Arrays,
    held: Arrays,
    scale: Scale,
    choice: dict,
    seed: int,
    settings: LatentOdeSettings,
) -> Iterator[Block]:
    """Train one number of hidden states on free rollouts of all fitted events."""
    hidden = choice["latent_dimension"]
    rng = np.random.default_rng([seed, hidden])
    step, n = spacing(fitted) / scale.time_unit, settings.rk4_substeps
    (y, u), (held_y, held_u) = scale.inside(fitted), scale.inside(held)
    outputs, channels = y.shape[-1], y.shape[-1] + u.shape[-1]
    inner = [settings.width] * settings.depth
    weights = {
        "dynamics": _uniform(
            [channels + hidden, *inner, outputs + hidden],
            rng,
            settings.final_layer_scale,
        ),
        "encoder": _uniform([channels, settings.encoder_width, hidden], rng),
    }
    true, held_true = (_time_first(scale.output(values, np)) for values in (y, held_y))

    def total(weights):
        found = latent_ode_curves(
            weights, scale, jnp.asarray(y), jnp.asarray(u), step, n
        )
        return jnp.mean((found[1:] - true[1:]) ** 2)

    @partial(jax.jit, static_argnums=1)
    def learn(state, times):
        def once(state, _):
            loss, slope = jax.value_and_grad(total)(state[0])
            size = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree.leaves(slope)))
            shrink = jnp.minimum(1.0, settings.gradient_clip / (size + 1e-6))
            slope = jax.tree.map(lambda g: g * shrink, slope)
            return adam(state, slope, settings.learning_rate), loss

        return lax.scan(once, state, None, length=times)

    @jax.jit
    def judge(weights):
        found = latent_ode_curves(
            weights, scale, jnp.asarray(held_y), jnp.asarray(held_u), step, n
        )
        return jnp.mean((found - held_true) ** 2)

    state, done = adam_start(weights), 0
    while done < settings.iterations:
        times = min(settings.evaluate_every, settings.iterations - done)
        state, losses = learn(state, times)
        done += times
        if not np.isfinite(losses).all():
            yield Block(done, note={"diverged": True})
            return
        error = float(judge(state[0]))
        weights = state[0] if np.isfinite(error) else None
        yield Block(done, error, weights, {"loss": float(losses[-1])})
