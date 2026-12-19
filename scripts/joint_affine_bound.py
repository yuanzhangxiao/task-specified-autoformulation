"""Use affine observation equations even when their upstream dynamics can change."""

from __future__ import annotations

import numpy as np

from autoformalism.research import trajectory_function_fitting as solver
from scripts.history_certificate import affine
from scripts.specification_contrast import whiten


def rank_cost(a: np.ndarray) -> float:
    """Lower-bound the squared distance to a matrix with dependent columns.

    W is an approximate left inverse. For every unit vector v,
    1 <= ||I-WA||_F + ||W||_F ||Av||. A poor inverse weakens this bound.
    Singular or uncertain directions must never be silently dropped.
    """
    a = np.asarray(a, float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Need a finite nonempty matrix")
    n, p = a.shape
    if n < p:
        return 0.0
    guard = 64 * np.finfo(float).eps * (n + p)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            inv = np.linalg.pinv(a)
            size = np.linalg.norm(inv)
            if not size:
                return 0.0
            err = np.linalg.norm(np.eye(p) - inv @ a)
            pad = guard * (1 + size * np.linalg.norm(a))
            if not np.isfinite([size, err, pad]).all() or err + pad >= 1:
                return 0.0
            return float(((1 - err - pad) / (size * (1 + guard))) ** 2)
    except (ArithmeticError, np.linalg.LinAlgError):
        return 0.0


def _blocks(rows, scales, sources, output, sd, length):
    # Apply the same row transformation to the predictors and the response.
    # Separate target scales amount to a change of the unknown coefficients.
    predicted = [*sorted(sources & scales.keys()), output]
    known = sorted(sources - scales.keys())
    mats = []
    for row in rows:
        t = np.asarray(row.time)
        public = (
            row.inputs
            | row.auxiliaries
            | {k: np.full_like(t, v, dtype=float) for k, v in row.covariates.items()}
            | {"t": t}
        )
        x = np.column_stack(
            [
                np.ones(len(t)),
                *(public[k] for k in known),
                *(np.asarray(row.targets[k]) / scales[k] for k in predicted),
            ]
        )
        mats.append((t, x[1:]))
    # Drop only exact constants already in the intercept, before whitening.
    p = len(known) + 1
    supplied = np.vstack([x[:, :p] for _, x in mats])
    active = np.r_[True, np.ptp(supplied[:, 1:], axis=0) > 0]
    cols = np.vstack(
        [
            x / np.sqrt(len(rows) * len(scales) * len(x))
            if sd is None
            else whiten(t[1:], x, sd, length * (t[-1] - t[0]))
            for t, x in mats
        ]
    )
    supplied = cols[:, :p][:, active]
    obs = cols[:, p:]
    # Scale the known columns only. The relaxation even allows these columns
    # to move, so increasing their norm makes an alteration more expensive.
    supplied = (
        supplied / np.linalg.norm(supplied, axis=0) * max(1.0, np.linalg.norm(obs))
    )
    return np.column_stack([supplied, obs])


def loss_bound(
    spec: dict,
    rows: list[dict],
    scales: dict[str, float],
    *,
    sd: float | None = None,
    length: float | None = None,
) -> float:
    """Relax a shared affine readout to total least squares on observed outputs.

    A fixed row in a supplied signal cannot move. An observed upstream
    trajectory can move freely, as long as its contribution to loss is counted.
    A latent predictor without observations precludes this particular proof.
    """
    g = spec["graph"]
    f = solver.validate_formula(g, spec["formula"])
    if not scales or not all(np.isfinite(v) and v > 0 for v in scales.values()):
        raise ValueError("Expected positive target scales")
    if (sd is None) != (length is None) or (
        sd is not None
        and (not np.isfinite([sd, length]).all() or sd <= 0 or length < 0)
    ):
        raise ValueError("Invalid observation law")
    candidates = []
    for target in scales:
        if g["variable_types"][target] != "algebraic":
            continue
        sources = set(g["sources"][target])
        if target in sources or (sources & g["variable_types"].keys()) - scales.keys():
            continue
        if affine(f["equations"][target], set(f["parameters"])):
            candidates.append((sources, target))
    if not candidates:
        return 0.0
    train = solver._rows(rows, "train")
    if set(train[0].targets) != set(scales):
        raise ValueError("Loss must include each observed predictor")
    # Several relations may involve the same errors. Do not double count.
    return max(
        rank_cost(_blocks(train, scales, s, y, sd, length)) for s, y in candidates
    )
