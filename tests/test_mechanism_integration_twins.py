import numpy as np
import pytest

from scripts.mechanism_integration import twins


def test_two_physical_interpretations_with_identical_observed_outputs(tmp_path):
    c = twins.controls()
    assert max(c["max_visible_gap"], c["max_transform_gap"]) < 1e-13
    assert c["max_latent_gap"] > 0.1
    a = c["audits"]
    for name in ("fast", "slow", "rescaled"):
        v = a[name]
        right = "slow" if name == "slow" else "fast"
        wrong = "fast" if right == "slow" else "slow"
        assert v["chosen"] == {right: 5}
        assert not v["radii"][right]["exact_link_excluded"]
        assert v["radii"][wrong]["exact_link_excluded"]
        for m in ("levels", "contrast"):
            assert v[m][right] < 1e-24 < 0.01 < v[m][wrong]
    assert a["two_units"]["ties"]["groups_with_ties"] == 5
    assert not a["constant"]["chosen"]
    assert a["constant"]["status"] == "constant_sensor"
    assert twins.run(tmp_path) == twins.run(tmp_path, verify=True)


def test_rates_and_samples():
    with pytest.raises(ValueError):
        twins.simulate(np.array([[0, 1]]), 0, 2, 0.25)
    u = np.random.default_rng(5).normal(size=(3, 60))
    for b, d in ((1.0, 1.0), (0.2, 0.5), (4.0, 0.3)):
        z, y = twins.simulate(u, b, d, 0.1)
        w, v = twins.simulate(u, d, b, 0.1)
        assert np.max(abs(y - v)) < 1e-13 and np.max(abs(w - z - (b - d) * y)) < 1e-13
