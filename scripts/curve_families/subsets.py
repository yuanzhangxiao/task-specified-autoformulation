"""Exhaust a small additive library for a measured linear response.

The only output-dependent rate is the fixed decay. The new features
can be nonlinear in the supplied signals. Superposition then holds
exactly for the numerical rollout as well as the continuous equation.
"""

from __future__ import annotations

from itertools import combinations, islice

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate

TIE = 1e-12
RCOND = 1e-12
LIMIT = 3
Support = tuple[int, ...]


def _rates(names: tuple[str, ...], expressions: tuple[str, ...]):
    """Compile trusted input slots and restricted expressions, excluding feedback."""
    import casadi as ca

    if not names or len(set(names)) != len(names):
        raise ValueError("Distinct input names required")
    parser = RestrictedParser()
    x = ca.SX.sym("x", len(names))
    symbols = dict(zip(names, ca.vertsplit(x), strict=True))
    rates = [1, x]
    for text in expressions:
        validated = parser.parse(text, location="input term")
        if not validated.symbols <= symbols.keys():
            raise ValueError("A term depends on a quantity outside the input set")
        rates.append(_translate(ca, validated, symbols))
    return ca.Function("rates", [x], [ca.cse(ca.vertcat(*rates))])


def design(
    rows: list[dict],
    output: str,
    names: tuple[str, ...],
    expressions: tuple[str, ...],
    decay: float,
    scale: float,
    parts: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack weighted RK4 responses. The squared residual norm is event mean NMSE."""
    if (
        not rows
        or output in names
        or not np.isfinite([scale, decay]).all()
        or scale <= 0
        or decay < 0
        or not isinstance(parts, int)
        or parts < 1
    ):
        raise ValueError("Invalid scalar response design")
    rate = _rates(names, expressions)
    blocks, obs = [], []
    for row in rows:
        t = np.asarray(row["time"], dtype=float)
        x = np.asarray([row["inputs"][k] for k in names], dtype=float)
        y = np.asarray(row["targets"][output], dtype=float)
        if (
            t.ndim != 1
            or t.size < 2
            or y.shape != t.shape
            or x.shape != (len(names), t.size)
            or not all(np.isfinite(q).all() for q in (t, x, y))
            or np.any(np.diff(t) <= 0)
        ):
            raise ValueError("Expected finite aligned observations at increasing times")
        h = np.diff(t) / parts
        z = -decay * h
        # For a substep the coefficient on the incoming level is the RK4
        # stability polynomial. The remaining weights multiply left,
        # middle and right samples of the prescribed forcing.
        carry = 1 + z * (1 + z * (1 / 2 + z * (1 / 6 + z / 24)))
        weights = np.zeros((len(h), 2 * parts + 1))
        for k in range(parts):
            w = h * carry ** (parts - k - 1) / 6
            weights[:, 2 * k] += w * (1 + z + z**2 / 2 + z**3 / 4)
            weights[:, 2 * k + 1] += w * (4 + 2 * z + z**2 / 2)
            weights[:, 2 * k + 2] += w
        frac = np.linspace(0, 1, 2 * parts + 1)
        u = x[:, :-1, None] + np.diff(x, axis=1)[:, :, None] * frac
        values = np.asarray(rate(u.reshape(len(names), -1))).reshape(-1, *weights.shape)
        block = np.einsum("fij,ij->if", values, weights)
        step = carry**parts
        for j in range(1, len(h)):
            block[j] += step[j] * block[j - 1]
        norm = scale * np.sqrt(len(rows) * len(h))
        blocks.append(block / norm)
        obs.append((y[1:] - y[0] * np.cumprod(step)) / norm)
    a, b = np.vstack(blocks), np.concatenate(obs)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Nonfinite response matrix")
    return a, b


def _supports(ids: tuple[int, ...], size: int):
    """Generate each unordered support exactly once, including the empty one."""
    for k in range(size + 1):
        yield from combinations(ids, k)


def losses(
    a: np.ndarray, b: np.ndarray, fixed: int, menus: dict[str, Support]
) -> dict[Support, float]:
    """Project out the mandatory columns and score every legal addition by SVD."""
    if (
        a.ndim != 2
        or b.shape != (a.shape[0],)
        or not b.size
        or not 0 < fixed <= a.shape[1]
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or not menus
    ):
        raise ValueError("Invalid design or menus")
    # The triangular factor preserves all joint residual norms while
    # removing the observation dimension from the subset enumeration.
    scale = np.linalg.norm(a, axis=0)
    reduced = np.linalg.qr(
        np.column_stack((a / np.where(scale > 0, scale, 1), b)), mode="r"
    )
    base, rest = reduced[:, :fixed], reduced[:, fixed:]
    rest = rest - base @ np.linalg.lstsq(base, rest, rcond=RCOND)[0]
    columns, residual = rest[:, :-1], rest[:, -1]
    result = {(): float(residual @ residual)}
    for ids in menus.values():
        if tuple(sorted(set(ids))) != ids or any(
            i < 0 or i >= columns.shape[1] for i in ids
        ):
            raise ValueError("Expected ordered distinct indices in the menu")
        for size in range(1, LIMIT + 1):
            todo = (s for s in combinations(ids, size) if s not in result)
            while batch := list(islice(todo, 512)):
                stacked = columns.T[np.asarray(batch)].transpose(0, 2, 1)
                u, s, _ = np.linalg.svd(stacked, full_matrices=False)
                coef = (u.swapaxes(1, 2) @ residual) * (s > RCOND)
                err = residual - (u @ coef[..., None])[..., 0]
                scores = np.einsum("ij,ij->i", err, err)
                if not np.isfinite(scores).all():
                    raise ArithmeticError("Nonfinite projected loss")
                result.update(zip(batch, scores.tolist(), strict=True))
    return result


def select(scores: dict[Support, float], ids: Support) -> dict[str, list[Support]]:
    """Compare the best support under each cap with irrevocable forward additions."""

    def best(choices):
        options = list(choices)
        threshold = min(scores[x] for x in options) + TIE
        return min(
            (x for x in options if scores[x] <= threshold), key=lambda x: (len(x), x)
        )

    current = ()
    greedy, optimal = [], []
    for size in range(1, LIMIT + 1):
        additions = [tuple(sorted((*current, i))) for i in ids if i not in current]
        current = best([current, *additions])
        greedy.append(current)
        optimal.append(best(_supports(ids, size)))
    return {"greedy": greedy, "exhaustive": optimal}


def coefficients(
    a: np.ndarray, b: np.ndarray, fixed: int, terms: Support, expected: float
) -> list[float]:
    """Recompute the selected fit directly on the original rows, checking its loss."""
    x = a[:, [*range(fixed), *(fixed + i for i in terms)]]
    scale = np.linalg.norm(x, axis=0)
    scale = np.where(scale > 0, scale, 1)
    beta = np.linalg.lstsq(x / scale, b, rcond=RCOND)[0] / scale
    err = x @ beta - b
    if not np.isfinite(beta).all() or not np.isclose(
        err @ err, expected, rtol=1e-8, atol=TIE
    ):
        raise ArithmeticError("The direct fit did not reproduce the subset loss")
    return beta.tolist()
