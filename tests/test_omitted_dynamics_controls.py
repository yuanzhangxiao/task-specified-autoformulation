"""Independent pulse solutions and paired accuracy checks."""

import json

import numpy as np
import pytest
from scipy.linalg import expm

from scripts import mechanism_controls as mc
from scripts import omitted_dynamics_controls as sim


def test_pulses_and_applicable_switches():
    bank, _ = mc._bank()
    base, cascade, hill, both = sim._means(bank)
    for i, amplitude in enumerate(sim.controls.AMPLITUDES):
        np.testing.assert_allclose(base[:, i], mc._means(bank, amplitude)[:, 1:])
    np.testing.assert_array_equal(base[:, 0], hill[:, 0])
    np.testing.assert_array_equal(cascade[:, 0], both[:, 0])
    for other, column in ((cascade, 1), (hill, 3), (both, 1)):
        changed = np.any(other != base, axis=(1, 2))
        np.testing.assert_array_equal(changed, bank[:, column] > 0)

    # Independently propagate [z, x, 1] at each pulse transition.
    d, g, k, sat = bank[-1]
    assert sat and d and g
    for i, amplitude in enumerate(sim.controls.AMPLITUDES):
        state = np.array([0.0, 0.0, 1.0])
        for j, dt in enumerate(np.diff(mc.TIME)):
            u = amplitude if 1 <= mc.TIME[j] < 4 else 0
            f = 2 * u**2 / (1 + u**2)
            state = expm(dt * k * np.array([[-1, 0, f], [1, -1, 0], [0, 0, 0]])) @ state
            u_next = amplitude if 1 <= mc.TIME[j + 1] < 4 else 0
            assert both[-1, i, j] == pytest.approx(d * u_next + g * state[1])


def test_paired_se_clusters_over_shapes_and_claims():
    x = np.array([[[1.0], [0.0]], [[0.0], [0.0]]])
    report = sim._summary(
        {
            "narrow_full": x,
            "narrow_windows": x,
            "expanded_full": np.zeros_like(x),
            "expanded_windows": x,
        },
        np.zeros((2, 1), bool),
    )
    # Two paired improvements, 0.5 and 0.0. The four rows are dependent.
    improved = report["scores"]["expanded_full"]
    assert improved["improvement"] == pytest.approx(0.25)
    assert improved["improvement_se"] == pytest.approx(0.25)
    assert report["window_gain"]["expanded"]["se"] == pytest.approx(0.25)
    conf = report["scores"]["narrow_full"]["confident"]
    assert (conf["wrong"], conf["count"], conf["coverage"]) == (1, 4, 1.0)


def test_prior_mixture_paired_with_fixed_shapes():
    report = sim.run(1024, 123)
    assert json.loads(json.dumps(report, allow_nan=False)) == sim.run(1024, 123)
    rows = report["scenarios"]
    assert rows["matched"]["changed"] is rows["mixture"]["changed"] is None
    assert rows["cascade"]["changed"]["draws"] == rows["both"]["changed"]["draws"]
    assert 0 < rows["hill"]["changed"]["draws"] < rows["cascade"]["changed"]["draws"]
    mixture = rows["mixture"]["all"]
    for key, score in mixture["scores"].items():
        terms = [rows[name]["all"]["scores"][key] for name in sim.SHAPES]
        assert score["brier"] == pytest.approx(np.mean([t["brier"] for t in terms]))
        for field in ("count", "wrong"):
            assert score["confident"][field] == sum(
                t["confident"][field] for t in terms
            )
    assert mixture["window_gain"]["expanded"]["mean"] < 0
    assert rows["cascade"]["all"]["window_gain"]["narrow"]["mean"] > 0
    assert rows["cascade"]["changed"]["scores"]["expanded_full"]["improvement"] > 0


def test_empty_groups_and_invalid_settings():
    for n in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="draw"):
            sim.run(n, 0)
    for seed in (-1, True, 1.5):
        with pytest.raises(ValueError, match="seed"):
            sim.run(1, seed)
    rows = sim.run(1, 2)["scenarios"]
    assert rows["hill"]["changed"] is None
    assert rows["mixture"]["all"]["window_gain"]["narrow"]["se"] is None
    assert json.dumps(rows, allow_nan=False)
