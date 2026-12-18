"""Tests of temporal and geographic scoring boundaries."""

import numpy as np
import pandas as pd
import pytest

from scripts import deg_transfer as check


def example(n):
    return pd.DataFrame(
        {
            "age": np.arange(6, 6 + n),
            "cases": np.full(n, 40.0),
            "py": np.full(n, 100000.0),
            "rate1e5": np.full(n, 40.0),
        }
    )


def test_geographic_scales():
    frame = example(13)
    rates = np.full(100, 20.0)
    scores = check.score(rates, frame, False)
    assert (
        scores["scale"] == 2 and scores["mape"] == 50 and not scores["rescaled_65plus"]
    )
    frame.loc[8:, ["rate1e5", "cases"]] *= 2
    altered = check.score(rates, frame, False)
    assert altered["scale"] == 2 and altered["rescaled_65plus"] == 50
    with pytest.raises(ValueError, match="alignment"):
        check.score(rates, frame, True)


def test_two_oldest_groups():
    out = check.score(np.arange(100), example(14), True)
    assert out["predicted"][-2:] == [87.0, 94.5]
    assert out["last_sensitivity"] == [92.0, 94.5] and "scale" not in out


def test_freeze_before_transfer(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "read", lambda *a: pytest.fail("Data exposed"))
    monkeypatch.setattr(check, "inventory", lambda *a: {"annual": {}})
    with pytest.raises(ValueError, match="Lock"):
        check.run(tmp_path, tmp_path, True)
    check.run(tmp_path, tmp_path, False)
    assert (tmp_path / "forecasts.json").exists()
