import numpy as np
import pytest

from scripts.physical_evidence import rivals


def test_history_resets_at_each_clock_and_does_not_peek():
    t = np.tile(np.arange(5), 2)
    x = np.column_stack([t, np.arange(10) ** 2])
    panel = rivals.expand(x, [5, 5])
    assert panel["quadratic"].shape == (10, 5)
    assert panel["history"][:, 2].tolist() == [0, 1, 3, 5, 7, 0, 11, 13, 15, 17]
    x[4, 1] += 100
    new = rivals.expand(x, [5, 5])
    for k, v in panel.items():
        assert np.array_equal(v[:4], new[k][:4])
        assert np.array_equal(v[5:], new[k][5:])
    with pytest.raises(ValueError, match="clock"):
        rivals.expand(x, [10])


def test_a_quadratic_can_destroy_specificity_at_the_same_target_error():
    clock = np.tile(np.arange(24), 2)
    x = np.random.default_rng(14).normal(size=len(clock))
    observed = np.column_stack((clock, x))
    y = 3 + x * x
    menu = rivals.expand(observed, [24, 24])
    ip = list(range(24))
    ix = list(range(24, 48))
    main = rivals.compare(observed, y, ip, ix, 1.0)
    assert main["rms"] > 0.1
    d = {
        "sampling": {"pilot": ip, "complete": ix, "assessment": {"2": {"indices": ix}}}
    }
    panel = {
        "refined": {
            "nearest_rival": "proxy",
            "normalized_rms": {"proxy": main["rms"], "proposed": 0.01},
            "status": "within_and_separated",
        }
    }
    c = {"unit": 1, "policy": {"tolerance": 0.1}, "panels": {"grid": panel, "2": panel}}
    extra = rivals.assess(d, c, y, menu)["panel"]
    assert extra["status"] == "another_explanation_fits"
    assert extra["target"] == 0.01
    assert extra["rivals"]["quadratic"]["rms"] < 1e-12
    assert extra["rivals"]["quadratic"]["transfer"] < 1e-12


def test_saturation_or_missing_pilot_identification_is_explicit():
    t = np.arange(12, dtype=float)
    x = np.column_stack((t, np.maximum(t - 6, 0) ** 2))
    out = rivals.compare(x, t, [0, 1, 2], list(range(3, 12)), 1)
    assert out["status"] == "evaluated" and out["transfer"] is None
    assert rivals.compare(x, t, [1, 2, 3], [7, 8], 1)["status"] == "saturated"
    with pytest.raises(ValueError, match="separate"):
        rivals.compare(x, t, [1, 2], [2, 3], 1)


def test_public_design_is_locked_to_identical_pilot_and_uses_no_readings():
    from scripts.physical_evidence import sampling, timing

    clocks = [np.arange(11) for _ in range(16)]
    groups = [str(i) for i in range(len(clocks))]
    x, z = np.random.default_rng(29).normal(size=(2, 176))
    current = {"driver": z, "proxy": np.column_stack([np.tile(clocks[0], 16), x])}
    richer = current | rivals.expand(current["proxy"], [11] * 16)
    initial = sampling.design(clocks, groups, current)
    out = timing.compare_designs(clocks, groups, richer, initial)
    assert out["original"] == initial["assessment"]["2"]
    assert len(out["replanned"]["indices"]) == 24
    assert len(out["all_five"]["indices"]) == 60
    score = out["replanned"]["separation"]
    ix = out["original"]["indices"]
    assert score >= sampling.panel_at(richer, ix).distances(z[ix])[0, 1:].min()
    with pytest.raises(ValueError, match="pilot"):
        timing.compare_designs(clocks, groups, richer, initial | {"pilot": [0]})
