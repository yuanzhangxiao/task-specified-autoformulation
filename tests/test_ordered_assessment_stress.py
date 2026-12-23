"""Assumption violations are explicitly coupled to the valid controls."""

import numpy as np
import pytest

from scripts.ordered_assessment import exchange, simulate, stress


def test_only_query_bias_separates_design_violation():
    s = simulate.Source.build("matched")
    p = stress.panels(s, 0, np.random.default_rng(648))
    for i, x in enumerate([s.d.a, s.d.b]):
        assert p["biased"][i] - p["serial"][i] == pytest.approx(
            0.75 * x[:, 0, 1:].ravel()
        )
    assert set(p) == set(exchange.settings()["controls"])


def test_smoke_resume_cannot_pass_as_experiment(tmp_path):
    tag = stress.run(tmp_path, 1, True)
    assert tag["systems"] == 6 and tag == stress.run(tmp_path, 1, True)
    with pytest.raises(ValueError, match="Unregistered"):
        list(stress.checked(tmp_path, tag["manifest"]))
