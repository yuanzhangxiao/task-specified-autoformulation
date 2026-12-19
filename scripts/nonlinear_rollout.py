"""Interval enclosures for the discrete RK4 predictor over parameter boxes.

Lift the verified scalar instruction stream of the restricted CasADi compiler.
This keeps its exact initializer order, algebraic substitutions and division
guard. The interval rules are inclusion preserving in real arithmetic. Floating
point evaluations add conservative slack under conventional elementary function
accuracy, without a machine-checked rounding guarantee. This does not enclose the
continuous ODE between or at integration steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from autoformalism.research import trajectory_function_fitting as solver

# Leave headroom for elementary functions, the underlying library's rounding
# and vectorized interpolation. Handle subnormals via a small absolute floor.
_R = 32 * np.finfo(float).eps
_A = 1e-300
_HUGE = 1e140
_CHUNK = 16


def _extend(a, b):
    return a - (_R * ca.fabs(a) + _A), b + (_R * ca.fabs(b) + _A)


def _extremes(a, b, c, d):
    """Outward product of arbitrary real boxes."""
    x, y, z, w = a * c, a * d, b * c, b * d
    return _extend(
        ca.fmin(ca.fmin(x, y), ca.fmin(z, w)),
        ca.fmax(ca.fmax(x, y), ca.fmax(z, w)),
    )


def _range_abs(a, b):
    return ca.fmax(0, ca.fmax(a, -b)), ca.fmax(-a, b)


def _apply(op: int, x, y=None):
    """Return both endpoint expressions and a whole-box domain condition."""
    a, b = x
    if y is not None:
        c, d = y
        if op == ca.OP_ADD:
            return _extend(a + c, b + d), True
        if op == ca.OP_SUB:
            return _extend(a - d, b - c), True
        if op == ca.OP_MUL:
            return _extremes(a, b, c, d), True
        if op == ca.OP_DIV:
            return _extremes(a, b, *_extend(1 / d, 1 / c)), ca.logic_or(c > 0, d < 0)
        if op == ca.OP_FMIN:
            return (ca.fmin(a, c), ca.fmin(b, d)), True
        if op == ca.OP_FMAX:
            return (ca.fmax(a, c), ca.fmax(b, d)), True
        # Boolean instructions produced by the guarded denominator.
        if op == ca.OP_LE:
            return (b <= c, a <= d), True
        if op == ca.OP_IF_ELSE_ZERO:
            lo = ca.if_else(a, c, ca.if_else(b, ca.fmin(0, c), 0))
            hi = ca.if_else(a, d, ca.if_else(b, ca.fmax(0, d), 0))
            return (lo, hi), True
    if op == ca.OP_NOT:
        return (ca.logic_not(b), ca.logic_not(a)), True
    if op == ca.OP_NEG:
        return (-b, -a), True
    if op == ca.OP_INV:
        return _extend(1 / b, 1 / a), ca.logic_or(a > 0, b < 0)
    if op == ca.OP_FABS:
        return _range_abs(a, b), True
    if op == ca.OP_SQ:
        c, d = _range_abs(a, b)
        lo, hi = _extend(c * c, d * d)
        return (ca.fmax(lo, 0), hi), True
    if op == ca.OP_SQRT:
        lo, hi = _extend(ca.sqrt(a), ca.sqrt(b))
        return (ca.fmax(lo, 0), hi), a >= 0
    if op == ca.OP_LOG:
        return _extend(ca.log(a), ca.log(b)), a > 0
    if op == ca.OP_EXP:
        lo, hi = _extend(ca.exp(a), ca.exp(b))
        return (ca.fmax(lo, 0), hi), True
    if op == ca.OP_TANH:
        return _extend(ca.tanh(a), ca.tanh(b)), True
    if op == ca.OP_SIN:
        # Sine is 1-Lipschitz. Enforce its global range on wide boxes.
        v = ca.sin(a)
        r = (b - a) * (1 + _R) + _R
        return (ca.fmax(-1, v - r), ca.fmin(1, v + r)), True
    raise ValueError(f"Unsupported interval opcode {op}")


def _lift(fn: ca.Function) -> ca.Function:
    """Replace each scalar register by an endpoint pair. No source execution."""
    if fn.n_out() != 1 or not fn.is_a("SXFunction"):
        raise ValueError("Expected a scalar instruction stream with one output")
    inputs = [ca.SX.sym(f"p{i}", 2 * fn.numel_in(i)) for i in range(fn.n_in())]
    if any(not fn.sparsity_in(i).is_dense() for i in range(fn.n_in())):
        raise ValueError("Sparse inputs require explicit unpacking")
    out = ca.SX.zeros(2 * fn.numel_out(0))
    positions = fn.sparsity_out(0).get_triplet()[0]
    valid = ca.SX(1)
    work = {}
    for i in range(fn.n_instructions()):
        op = fn.instruction_id(i)
        args = fn.instruction_input(i)
        dest = fn.instruction_output(i)
        if op == ca.OP_INPUT:
            p, j = args
            k = fn.numel_in(p)
            pair = inputs[p][j], inputs[p][k + j]
        elif op == ca.OP_CONST:
            v = ca.SX(fn.instruction_constant(i))
            pair = v, v
        elif op == ca.OP_OUTPUT:
            j = positions[dest[1]]
            out[j], out[fn.numel_out(0) + j] = work[args[0]]
            continue
        else:
            pair, ok = _apply(op, *(work[j] for j in args))
            if ok is not True:
                valid = ca.logic_and(valid, ok)
        a, b = pair
        fits = ca.logic_and(a >= -_HUGE, b <= _HUGE)
        valid = ca.logic_and(valid, ca.logic_and(fits, a <= b))
        work[dest[0]] = pair
    return ca.Function("box_" + fn.name(), inputs, [out, valid])


def _pack(v, margin=0):
    """Join data endpoints and concatenate events along the time axis."""
    x = np.concatenate((v - margin, v + margin), axis=1)
    return ca.DM(np.concatenate(list(x), axis=1))


def _forcing(model, rows, size: int, steps: int):
    """Bound the original linear interpolants even at rounded substep endpoints."""
    data, initial, times = [], [], []
    for r in rows:
        readings, _ = model._initial_args(r)
        initial.append(readings)
        public = (
            {"t": r.time}
            | r.inputs
            | r.auxiliaries
            | {k: (v,) * len(r.time) for k, v in r.covariates.items()}
        )
        idx = np.minimum(np.arange(size), len(r.time) - 1)
        data.append(
            np.array([public[k] for k in model.forcings]).reshape(
                len(model.forcings), len(r.time)
            )[:, idx]
        )
        times.append(np.diff(r.time)[idx[:-1].clip(max=len(r.time) - 2)])
    width = (size - 1) * steps
    u = np.stack(data)
    step = np.repeat(np.array(times)[:, None, :] / steps, steps, axis=2)
    left, right = u[:, :, :-1, None], u[:, :, 1:, None]
    fine = left + (right - left) * (np.arange(steps + 1) / steps)
    # The one-substep kernel interpolates its own midpoint. This padding also
    # includes the midpoint from the original multi-substep interpolation.
    pad = 4 * _R * (abs(left) + abs(right)) + _A
    shape = len(rows), len(model.forcings), width
    margin = np.repeat(pad, steps, axis=-1).reshape(shape)
    left = fine[:, :, :, :-1].reshape(shape)
    right = fine[:, :, :, 1:].reshape(shape)
    chunks = []
    for j in range(0, width, _CHUNK * steps):
        sl = slice(j, j + _CHUNK * steps)
        h = step[:, :, sl]
        chunks.append(
            (
                h.shape[-1],
                _pack(left[:, :, sl], margin[:, :, sl]),
                _pack(right[:, :, sl], margin[:, :, sl]),
                _pack(h, _R * h + _A),
            )
        )
    return (
        _pack(np.asarray(initial)[:, :, None]),
        _pack(u),
        tuple(chunks),
    )


@dataclass
class Enclosure:
    """Prepared interval transfer for one fixed model, grid and training panel."""

    parameters: list[str]
    substeps: int
    initial: ca.Function
    chunks: dict[int, ca.Function]
    observe: ca.Function
    readings: ca.DM
    supplied: ca.DM
    forcing: tuple
    observed: np.ndarray
    scales: np.ndarray
    counts: np.ndarray

    def enclose(self, lo, hi) -> tuple[np.ndarray, np.ndarray]:
        """Predict lower and upper values in (event, target, time) order.

        Invalid arithmetic or missing samples give an unrestricted interval.
        Earlier valid samples can still be used in the objective.
        """
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        if (
            lo.shape != (len(self.parameters),)
            or hi.shape != lo.shape
            or (not np.isfinite([lo, hi]).all() or (lo > hi).any())
        ):
            raise ValueError("Expected one ordered finite interval per parameter")
        p = ca.DM(np.r_[lo, hi])
        n, m, size = self.observed.shape
        current, ok0 = self.initial(ca.repmat(p, 1, n), self.readings)
        state = np.zeros((current.size1(), n, size))
        valid = np.zeros((n, size), dtype=bool)
        state[:, :, 0] = current.full()
        valid[:, 0] = ok0.full().ravel() == 1
        at = 1
        for width, left, right, dt in self.forcing:
            if not valid[:, at - 1].any():
                break
            x, ok = self.chunks[width](
                current, ca.repmat(p, 1, width * n), left, right, dt
            )
            until = at + width // self.substeps
            take = slice(self.substeps - 1, None, self.substeps)
            state[:, :, at:until] = x.full().reshape(x.size1(), n, width)[:, :, take]
            keep = np.logical_and.accumulate(ok.full().reshape(n, width) == 1, axis=1)
            valid[:, at:until] = valid[:, at - 1 : at] & keep[:, take]
            current = state[:, :, until - 1]
            at = until
        y, known = self.observe(
            state.reshape(state.shape[0], n * size),
            ca.repmat(p, 1, n * size),
            self.supplied,
        )
        vals = y.full().reshape(2 * m, n, size).transpose(1, 0, 2)
        valid &= known.full().reshape(n, size) == 1
        valid &= np.isfinite(vals).all(axis=1)
        valid &= np.arange(size) <= self.counts[:, None]
        return (
            np.where(valid[:, None, :], vals[:, :m], -np.inf),
            np.where(valid[:, None, :], vals[:, m:], np.inf),
        )

    def lower(self, lo, hi) -> float:
        """Bound mean post-initial event and target NMSE using full lengths."""
        a, b = self.enclose(lo, hi)
        with np.errstate(over="ignore", invalid="ignore"):
            distance = np.maximum(0, np.maximum(a - self.observed, self.observed - b))
            terms = np.sum(
                (distance[:, :, 1:] / self.scales[None, :, None]) ** 2, axis=2
            )
            result = np.mean(terms / self.counts[:, None])
        return (
            max(0.0, float(result * (1 - 1e-12) - 1e-15))
            if np.isfinite(result)
            else 0.0
        )


def prepare(
    spec: dict,
    rows: list[dict],
    scales: dict[str, float],
    *,
    substeps: int = 1,
    prefix: int | None = None,
) -> Enclosure:
    """Enclose up to prefix post-initial samples, with a shared parameter vector."""
    if (
        type(substeps) is not int
        or substeps < 1
        or (prefix is not None and (type(prefix) is not int or prefix < 1))
    ):
        raise ValueError("Need positive substeps and prefix")
    train = solver._rows(rows, "train")
    if (
        not scales
        or set(scales) - train[0].targets.keys()
        or not all(np.isfinite(s) and s > 0 for s in scales.values())
    ):
        raise ValueError("Expected positive scales for observed targets")
    g = spec["graph"]
    if set(g["variable_types"].values()) - {"differential", "algebraic"} or any(
        rule["mode"] not in {"observed_initial", "map", "value"}
        or rule.get("scope", "shared_training") != "shared_training"
        for rule in g["initializers"].values()
    ):
        raise ValueError("Unsupported state or initialization scope")
    model = solver._Rollout(g, spec["formula"], list(scales), 1)
    counts = np.array([len(r.time) - 1 for r in train])
    size = 1 + min(max(counts), prefix if prefix is not None else max(counts))
    observed = np.zeros((len(train), len(scales), size))
    for i, r in enumerate(train):
        x = np.array([r.targets[k][:size] for k in scales])
        observed[i, :, : x.shape[1]] = x
    initial, supplied, forcing = _forcing(model, train, size, substeps)
    step = _lift(model.step)
    return Enclosure(
        model.parameters,
        substeps,
        _lift(model.initialize).map(len(train)),
        {width: step.mapaccum(width) for width in {q[0] for q in forcing}},
        _lift(model.observe).map(int(len(train) * size)),
        initial,
        supplied,
        forcing,
        observed,
        np.array(list(scales.values())),
        counts,
    )
