"""Private design diagnostics on held-out schedules. Never given to a learner.

They answer whether the held-out events can support the intended reading: are the
references finite, complete and large enough, does a control without any model
already pass, and how well could a purely linear model forecast the same events.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline

from autoformalism.benchmarks.expansion.events import KNOTS, Event, training
from autoformalism.benchmarks.expansion.release import claim_records, training_sd
from autoformalism.benchmarks.expansion.simulate import CHECK, Run, integrate
from autoformalism.benchmarks.expansion.systems import System

BASIS, RIDGE = 40, 1e-8


def _lag_basis(count: int) -> np.ndarray:
    """Cubic B-splines on a lag axis that resolves short lags, plus an instant term."""
    lag = np.log1p(np.arange(KNOTS) / 3.0) / np.log1p((KNOTS - 1) / 3.0)
    knots = np.r_[[0.0] * 3, np.linspace(0, 1, count - 2), [1.0] * 3]
    splines = BSpline.design_matrix(np.minimum(lag, 1 - 1e-12), knots, 3).toarray()
    return np.c_[np.eye(KNOTS)[:, :1], splines]


def _features(system: System, run: Run, rows: list[Event], basis) -> np.ndarray:
    """Convolutions of every input change and start-shift responses, per event."""
    rest = np.asarray(system.nominal)[:, None]
    blocks = []
    for j, e in enumerate(rows):
        change = run.inputs[:, j] - rest
        columns = [
            np.stack([np.convolve(u, b)[:KNOTS] for b in basis.T], axis=1)
            for u in change
        ]
        shift = dict(e.shift)
        columns += [shift.get(k, 0.0) * basis for k in system.shift_keys]
        blocks.append(np.concatenate(columns, axis=1))
    return np.stack(blocks)


def linear_floor(system: System, train: Run, held: Run, rows: list[Event]) -> dict:
    """Held-out error of a linear time-invariant input-output model.

    It is fitted to clean training data around the undisturbed run. The number shows
    how much of the forecast needs no nonlinearity: a method must do better before
    its accuracy says anything about nonlinear structure. A finite basis makes it an
    upper bound on the error of the best linear model.
    """
    basis = _lag_basis(BASIS)
    a = _features(system, train, training(system), basis)
    b = _features(system, held, rows, basis)
    design = a.reshape(-1, a.shape[-1])
    size = np.sqrt((design**2).mean(axis=0)) + 1e-12
    scaled = design / size
    gram = scaled.T @ scaled + RIDGE * len(scaled) * np.eye(scaled.shape[1])
    out = {}
    for k in system.hard:
        rest, sd = train.output(k, "train_zero"), float(train.outputs[k].std())
        target = (train.outputs[k] - rest).ravel()
        weights = np.linalg.solve(gram, scaled.T @ target) / size
        errors = {
            e.event_id: float(
                np.mean((b[j] @ weights - (held.outputs[k][j] - rest)) ** 2) / sd**2
            )
            for j, e in enumerate(rows)
            if e.split in ("validation", "test")
        }
        test = [v for i, v in errors.items() if i.startswith("test_")]
        val = [v for i, v in errors.items() if i.startswith("validation_")]
        out[k] = {
            "training_nmse": float(np.mean((design @ weights - target) ** 2) / sd**2),
            "validation_nmse": float(np.mean(val)),
            "test_nmse": float(np.mean(test)),
            "worst_test_event": max(
                (i for i in errors if i.startswith("test_")), key=errors.get
            ),
            "per_event_nmse": errors,
        }
    return out


def design_report(system: System, law: str, rows: list[Event]) -> dict:
    """Held-out side of one system and law for one schedule version."""
    train, held = (integrate(system, law, r) for r in (training(system), rows))
    check = integrate(system, law, rows, CHECK)
    sd = training_sd(system, train)
    return {
        "access": "design side only; never supply this file to a learner",
        "system": system.key,
        "law": law,
        "held_out_events": len(rows),
        "events_in_domain": int(system.valid(held.states).sum()),
        "solver_agreement_max_sd": max(
            float(np.abs(held.outputs[k] - check.outputs[k]).max()) / sd[k] for k in sd
        ),
        "claims": claim_records(system, law, train, held, rows),
        "linear_model": linear_floor(system, train, held, rows),
    }
