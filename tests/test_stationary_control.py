"""Exact control eligibility, native constraints and equilibrium calculations."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.process_evidence.coordinates import Link
from scripts.stationary_control.control import Stationary, detect, root
from tests.test_controlled_recovery import rows
from tests.test_feedback_paths_campaign import brief


def test_clean_stationary_control_uses_all_signals_and_exact_samples():
    b, raw = brief(), rows()
    obs = detect(b, raw, clean=True)
    assert obs["fixed"] == [1]
    assert obs["targets"]["y1"]["levels"] == [3.0]
    assert obs["targets"]["y1"]["status"] == "common_level"
    assert (
        detect(b, raw, clean=False)["targets"]["y1"]["status"]
        == "clean_data_not_declared"
    )
    raw[1]["auxiliaries"]["load"][-1] = np.nextafter(1.0, 2.0)
    assert detect(b, raw, clean=True)["targets"]["y1"]["status"] == "no_fixed_input"
    raw[1]["auxiliaries"]["load"][-1] = 1
    raw[1]["targets"]["position"][3] = np.nextafter(3.0, 2.0)
    assert (
        detect(b, raw, clean=True)["targets"]["y1"]["status"] == "no_stationary_target"
    )
    raw[0]["split"] = "unexpected"
    with pytest.raises(ValueError, match="training"):
        detect(b, raw, clean=True)


def test_inconsistent_controls_never_averaged():
    b, raw = brief(), rows()
    extra = deepcopy(raw[1])
    extra["inputs"]["drive"] = [0] * 9
    extra["targets"]["position"] = [2] * 9
    raw.insert(0, extra)
    contradicted = detect(b, raw, clean=True)["targets"]["y1"]
    assert contradicted["status"] == "contradictory_levels"
    assert contradicted["levels"] == [2, 3]
    extra["targets"]["position"][0] = 3
    assert (
        detect(b, raw, clean=True)["targets"]["y1"]["status"]
        == "departure_from_stationary_level"
    )
    extra["targets"]["position"] = [3] * 9
    assert detect(b, raw, clean=True)["targets"]["y1"]["stationary"] == [0, 2]


def link(power, kind="linear"):
    return Link(kind, "level", power, 1.0, "u1", "y1")


@pytest.mark.parametrize(
    ("mode", "level"),
    [
        ("linear", 0.3),
        ("cubic", -0.8),
        ("quadratic", 0.7),
        ("mixed", 0),
        ("mixed", 0.3),
        ("mixed", 0.8),
        ("mixed", -0.85),
        ("mixed", 1.0),
    ],
)
def test_constraint_including_the_active_rate_face(mode, level):
    law = link(mode)
    domain = "positive" if level > 0 else "unspecified"
    fixed = Stationary(law, level, domain)
    p = np.array([1, 90, 1, 15][: len(law.names)])
    q = fixed.reduce(p)
    theta, d = fixed.expand(q)
    assert root(law, theta, domain) == pytest.approx(level, abs=1e-14)
    assert law.rate(level, law.check(theta)) == pytest.approx(0, abs=1e-14)
    if level == 1 and mode == "mixed":
        np.testing.assert_allclose(theta[1:], [90, 1, 10])
    else:
        np.testing.assert_allclose(theta[1:], p[1:])
    if mode == "mixed":
        q[-1] = 65
    theta, d = fixed.expand(q)
    for axis in np.eye(len(q)):
        difference = (
            fixed.expand(q + axis * 1e-5)[0] - fixed.expand(q - axis * 1e-5)[0]
        ) / 2e-5
        np.testing.assert_allclose(d @ axis, difference, rtol=1e-7, atol=2e-9)
    assert abs(theta[0]) <= 100
    lo, hi = law.bounds()
    for endpoint in [lo[1:], hi[1:]]:
        assert root(law, fixed.expand(endpoint)[0], domain) == pytest.approx(level)
    with pytest.raises(ValueError, match="outside"):
        fixed.expand(hi[1:] + 1)


def test_admissible_equilibria_only_and_zero_boundary():
    basic = link("linear")
    assert root(basic, np.array([-1, 2, 0]), "positive") is None
    assert root(basic, np.array([0, 2, 0]), "nonnegative") == 0
    assert root(basic, np.array([-1, 2, 0]), "unspecified") == -0.5
    assert root(link("quadratic"), np.array([-1, 2, 0]), "positive") is None
    assert root(link("quadratic"), np.array([1, 2, 0]), "unspecified") is None
    assert root(link("linear", "odds"), np.array([2, 1, 1, 1]), "positive") is None
    assert root(link("linear", "log"), np.array([0, 1, 1]), "positive") is None
    for law, x, domain in [
        (basic, 1.2, "positive"),
        (basic, -1, "nonnegative"),
        (basic, 0, "positive"),
        (link("quadratic"), 0.1, "unspecified"),
        (replace(basic, link="odds", maximum=0.25), 0.4, "positive"),
    ]:
        with pytest.raises(ValueError, match="Inadmissible"):
            Stationary(law, x, domain)
