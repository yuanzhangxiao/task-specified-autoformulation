"""Train-only scalar discovery under renamed channels, units, and interventions."""

import json

import numpy as np
import pytest
from scipy.signal import lsim

from autoformalism.research.discovery_scalar import generate
from autoformalism.research.trajectory_function_fitting import (
    fit_formula,
    validate_formula,
)

PROMPT = """- flux(t): observed target [unit: A]
- pb1(t): supplied observation [unit: B]
- v(t): external forcing [unit: C]"""


def events(kind):
    t = np.linspace(0, 10, 101)
    rows = []
    for i in range(4):
        # All signals start at zero, then vary independently across events.
        a = np.sin((i + 1) * t)
        b = np.sin(0.5 * t + i * 0.1 * t)
        if kind == "shift":
            y = i + np.r_[0, np.cumsum(0.5 * np.diff(t) * (b[1:] + b[:-1]))] - 1.7 * a
        elif kind == "lag":
            _, y, _ = lsim(
                (
                    np.array([[-1, 1], [0, -0.1]]),
                    np.array([[0], [1]]),
                    np.array([[1, 0]]),
                    0.0,
                ),
                a,
                t,
                X0=[0, 0.2],
            )
        else:
            _, y, _ = lsim(([1], [1, 1]), a * b, t)
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": t.tolist(),
                "inputs": {"v": b.tolist()},
                "auxiliaries": {"pb1": a.tolist()},
                "targets": {"flux": y.tolist()},
                "covariates": {},
            }
        )
    return rows


def test_signed_shift_and_public_initial_reconstructed_without_derivatives():
    rows = events("shift")
    models = generate(PROMPT, rows, 12)
    assert models == generate(PROMPT, rows[::-1], 12)
    assert 1 <= len(models) <= 12
    assert len(
        {json.dumps(m["formula"], sort_keys=True, allow_nan=False) for m in models}
    ) == len(models)
    for m in models:
        validate_formula(m["graph"], m["formula"])
    m = models[0]
    assert m["family"] == "coordinate_shift"
    z = m["evidence"]["coordinate"]
    assert m["graph"]["sources"] == {"flux": sorted([z, "pb1"]), z: ["v"]}
    assert m["graph"]["initializers"][z]["public_initials"] == ["flux", "pb1"]
    fit = fit_formula(m["graph"], m["formula"], rows, max_evaluations=1)
    assert fit["training_nmse"] < 1e-20


def test_driver_search_includes_direct_and_multiple_memory_hypotheses():
    rows = events("lag")
    models = generate(PROMPT, rows, 12)
    assert {"memory_0", "memory_1", "memory_2", "sparse_levels"} <= {
        m["family"] for m in models
    }
    m = models[0]
    assert m["family"] == "memory_1"
    assert m["evidence"]["drivers"] == ["pb1"]
    fit = fit_formula(m["graph"], m["formula"], rows, max_evaluations=1)
    assert fit["training_nmse"] < 1e-12


def test_product_nomination_depends_on_training_improvement():
    (m,) = generate(PROMPT, events("product"), 1)
    assert m["family"] == "product_revision"
    e = m["evidence"]
    assert e["product"] == ["pb1", "v"]
    assert e["screen_nmse"] < 0.95 * e["parent_screen_nmse"]


def test_reject_unlisted_signals_multiple_targets_and_foreign_events():
    rows = events("shift")
    with pytest.raises(ValueError, match="Public channels"):
        generate(PROMPT.replace("pb1", "other"), rows, 3)
    with pytest.raises(ValueError, match="positive"):
        generate(PROMPT, rows, 0)
    with pytest.raises(ValueError, match="one target"):
        generate(
            PROMPT,
            [r | {"targets": r["targets"] | r["inputs"], "inputs": {}} for r in rows],
            3,
        )
    with pytest.raises(ValueError, match="unique train"):
        generate(PROMPT, [rows[0] | {"trajectory_id": "val_000"}], 3)


def test_contrast_only_for_like_units_and_prefers_one_term_when_tied():
    t = np.linspace(0, 10, 101)
    # A trapezoidal equilibrium response to constant forcing. The proxy fits
    # the two level coefficients independently as well as their difference.
    rows = []
    for i in range(4):
        u = 1.0 + i
        y = u + (2 * i - u) * (0.95 / 1.05) ** np.arange(len(t))
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": t.tolist(),
                "targets": {"output": y.tolist()},
                "inputs": {"signal": [u] * len(t)},
                "auxiliaries": {},
                "covariates": {},
            }
        )
    prompt = "- signal(t): supplied [unit: A]\n- output(t): target [unit: A]"
    levels = [m for m in generate(prompt, rows, 12) if m["family"] == "sparse_levels"]
    assert levels[0]["evidence"]["support"] == "contrast(output,signal)"
    other = generate(prompt.replace("target [unit: A]", "target [unit: B]"), rows, 12)
    assert all("contrast(" not in m["evidence"].get("support", "") for m in other)
