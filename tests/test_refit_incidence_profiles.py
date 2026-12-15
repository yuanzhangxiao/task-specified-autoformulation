"""Descriptive profile comparisons keep the open band's single denominator."""

import json

import numpy as np
import pytest

from scripts import refit_incidence_profiles as fit


def table():
    return fit.inc.Bands(np.arange(18.0) + 1, np.full(18, 1e5), 0)


def test_open_interval_carries_one_exposure_and_one_observation():
    w = fit.Window(0, 3)
    observed = w.data(table())
    r = np.arange(20.0) + 1
    raw = np.column_stack([r, r * r])
    assert w.pool(raw).shape == (18, 2)
    np.testing.assert_allclose(w.pool(raw)[-1], [19.0, (18**2 + 19**2 + 20**2) / 3])
    assert observed.expected(w.pool(r))[-1] == 19.0
    assert fit.Window(5).data(table()).cases.tolist() == list(range(6, 18))
    assert fit.Window(5, 2).data(table()).cases.tolist() == list(range(6, 19))
    with pytest.raises(ValueError):
        w.pool(r[:-1])
    with pytest.raises(ValueError):
        w.data(table().subset(0, 17))


def test_invalid_table_and_open_bin_score(tmp_path):
    p = tmp_path / "counts.tsv"
    p.write_text("age\tcases\tpy\n1\t10\t1000\n")
    with pytest.raises(ValueError, match="age group"):
        fit.read_table(p)
    data = table()
    r = data.observed.copy()
    r[:5] *= 2
    r[-1] *= 3
    row = fit.record(data, r, {})
    assert row["young_mape"] == pytest.approx(100)
    assert row["adult_mape"] == pytest.approx(0)
    assert row["mape"] == pytest.approx(700 / 18)


def test_closed_and_open_known_product():
    pytest.importorskip("casadi")
    spec = fit.ode.specification(
        {
            "states": [
                {"name": "x", "rhs": "1", "initial": "0"},
                {"name": "y", "rhs": "0", "initial": "1"},
            ],
            "output": "x*y",
        }
    )
    t = np.arange(20.0) / 20
    w = fit.Window(0, 2)
    expected = w.pool(1000 * np.diff(t * t) * 10 + 20)
    data = fit.inc.Bands(np.round(expected), np.full(18, 1e5), 0)
    record = fit.generated(data, w, {"spec": spec, "term": "B"}, ["x", "y"])
    np.testing.assert_allclose(record["predicted"], expected, atol=1e-7)
    np.testing.assert_allclose(record["estimate"]["gains"], [1000.0, 20.0], atol=1e-7)
    assert record["mape"] < 1e-7


def test_fresh_starts_match_existing_engine():
    pytest.importorskip("casadi")
    w = fit.Window(5)
    data = w.data(table())
    spec = fit.ode.specification(
        {"states": [{"name": "x", "rhs": "a*x", "initial": "1"}], "output": "x"}
    )
    previous = fit.ode.fit(spec, data, fit.study.PLAN)
    row = fit.generated(data, w, {"spec": spec, "term": "none"}, [])
    assert row["deviance"] == pytest.approx(previous["deviance"], abs=1e-6)
    c = fit.inc.candidates()[3]
    ref = fit.reference(data, w, c)
    direct = fit.inc.fit(c, c.compile(), data)
    assert ref["deviance"] == pytest.approx(direct["deviance"], rel=1e-5)


def test_persistent_inventory_refits(tmp_path, monkeypatch):
    pytest.importorskip("casadi")
    w = fit.Window(0)
    spec = fit.ode.specification(
        {
            "states": [
                {"name": "x", "rhs": "1", "initial": "0"},
                {"name": "y", "rhs": "0", "initial": "1"},
            ],
            "output": "x*y",
        }
    )
    monkeypatch.setattr(fit.inc, "candidates", lambda: [])
    args = table(), w, {"P108": {"spec": spec, "term": "none"}}, {}, tmp_path
    first = fit.fit_window(*args, "first")
    monkeypatch.setattr(fit, "generated", None)
    assert fit.fit_window(*args, "first") == first
    assert json.loads((tmp_path / w.title / "summary.json").read_text()) == first
    with pytest.raises(ValueError, match="checkpoint"):
        fit.fit_window(*args, "different")
