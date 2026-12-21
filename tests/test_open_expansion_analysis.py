import itertools

import numpy as np
import pytest

from scripts.open_expansion import analysis, assess, simulator


def tiny():
    return [
        {
            "block": b,
            "group": g,
            "draw": d,
            "method": m,
            "status": "ok",
            "relative_rate": 0.0,
            "train": 0.0,
            "selected_20b": 0,
            "new_operation": 0,
            "refined_nmse": 0.1,
            "max_grid_delta": 0.0,
            "nmse": float(b + d + (m == "20b")),
        }
        for b, g, d, m in itertools.product(
            range(2), simulator.GROUPS, range(3), assess.METHODS
        )
    ]


def test_match_before_resampling():
    ids = analysis.bootstrap(2)
    data = tiny()
    result = analysis.summarize(data, ids)
    assert result["methods"]["overall"]["20b"]["mean"] == 2.5
    for group in analysis.GROUPS:
        diff = result["differences"][group]["20b vs deterministic"]
        assert diff["interval"] == [1.0, 1.0]
        assert diff["practical"] == [0, 0, 6 if group == "overall" else 2]
    with pytest.raises(ValueError, match="duplicate"):
        analysis.summarize([*data[:-1], data[0]], ids)
    with pytest.raises(ValueError, match="Unpaired"):
        analysis.paired(np.ones((2, 1)), np.ones((1, 2)), ids)
    data[1].update(status="invalid_forecast", nmse=None)
    changed = analysis.summarize(data, ids)
    assert changed["methods"]["overall"]["deterministic"]["failed"] == 1
    assert "20b vs deterministic" not in changed["differences"]["overall"]
