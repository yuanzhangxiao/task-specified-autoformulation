"""Integrated checks of deterministic simulations and truth scoring."""

import numpy as np
import pytest

from scripts.efficient_assessment import scale_control, scoring


def test_size_control_reproducibility_and_counting():
    d = scale_control.family(2)
    assert len(d.points) == 16 and len(d.keys) == 4
    assert len({p.fails for p in d.points}) == 16
    study, timing = scoring.study(d, 1002, 0, n=19)
    assert study == scoring.study(scale_control.family(2), 1002, 0, n=19)[0]
    assert study["numerical_rank"] == 4
    assert "geometry" in timing
    for x in study["results"]:
        assert sum(x["truth"].values()) == 19
        a = x["arms"]
        assert a["full"]["complete"] == 19 * 16
        for v in a.values():
            assert v["survival_disagreements"] == 0 and v["tv_max"] <= 0.01
            assert sum(v["clauses"]["status"].values()) == 76
            assert sum(v["joint"]["status"].values()) == 19
            assert sum(v["calls_histogram"].values()) == 19
            assert v["clauses"]["status"] == a["full"]["clauses"]["status"]
            assert np.isfinite(v["joint"]["all"]["brier_sum"])
    with pytest.raises(ValueError):
        scale_control.family(5)
