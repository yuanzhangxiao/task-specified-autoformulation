"""A new paired-start panel uses training ranges and supplied inputs alone."""

import numpy as np
import pytest

from scripts.graph_family import paired_starts as ps


def fixture():
    return [
        {
            "trajectory_id": str(i),
            "time": [0.0, 1.0, 2.0, 3.0, 4.0],
            "inputs": {"w": [0.0, i, -i, 0.0, 0.0]},
            "targets": {"z": [v, 0.0, 0.0, 0.0, 1.0]},
            "auxiliaries": {},
            "covariates": {},
        }
        for i, v in [(1, 0.1), (2, 0.5), (3, -0.1)]
    ]


def test_paired_design_uses_scales_and_starts_but_no_other_observations():
    rows = fixture()
    roster = ps.design(rows)
    assert len(roster) == 16 and roster == ps.design(rows[::-1])
    for pair in roster:
        first, last = pair["low"], pair["high"]
        assert first["inputs"] == last["inputs"]
        assert first["initial"] == {"z": -0.1} and last["initial"] == {"z": 0.5}
        assert np.all(np.abs(np.array(first["inputs"]["w"])) <= 3)
        assert "targets" not in first and "targets" not in last
    rows[0]["targets"]["z"][1] += 2
    assert ps.design(rows) == roster
    for row in rows:
        row["targets"]["z"][0] = 0.0
    with pytest.raises(ValueError):
        ps.design(rows)
