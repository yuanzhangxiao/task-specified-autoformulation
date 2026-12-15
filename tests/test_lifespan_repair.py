"""Offline controls for fitting and automatic terminal revision."""

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from autoformalism.research import lifespan_repair as lr


def stock():
    return lr.ode.specification(
        {"states": [{"name": "x", "rhs": "a", "initial": "0"}], "output": "x"}
    )


def test_directions_and_protection():
    observed = np.array([20.0, 10.0, *range(11, 26), 20])
    data = lr.Bands(observed, np.full(18, 1e5), 0)
    row = lr.features(data, observed)
    assert lr.violations(row, row) == []
    assert lr.choose({}, row) == "parent"
    pred = observed.copy()
    pred[0] = 13
    pred[-1] = 32
    bad = lr.features(data, pred)
    assert bad["weak_decline"] == [0, 16]
    assert bad["wrong_sign"] == [16]
    assert "group" in lr.violations(bad, row)
    assert lr.choose({}, bad) is None
    with pytest.raises(ValueError):
        lr.features(data, -observed)


def test_grouping_and_preserved_graph():
    assert len(lr.menu(False)) == 15
    assert len(lr.menu(True)) == 10
    assert lr.pool(np.arange(19.0))[-1] == 17.5
    with pytest.raises(ValueError):
        lr.pool(np.arange(17.0))
    s = stock()
    with pytest.raises(ValueError):
        lr.Edit(3, True, True).apply(s)
    c = lr.Edit(2, True, False).apply(s)
    assert c["graph"]["sources"]["rate"] == ["t", "x"]
    assert c["formula"]["equations"]["x"] == s["formula"]["equations"]["x"]
    assert s["formula"]["equations"]["rate"] == "x"


def test_integrated_derivatives_and_first_year():
    pytest.importorskip("casadi")
    d = lr.Bands(np.arange(18.0) + 1, np.full(18, 1e5), 0)
    c = lr.Edit(2, True, True).apply(stock())
    model = lr.Risk(c, d, 19, lr.features(d, d.observed * 2))
    z = np.linspace(0.2, 1.1, len(model.names))
    _, j, _, g = model.evaluate(z)
    for idx, want in [(0, j), (2, g)]:
        np.testing.assert_allclose(
            approx_derivative(lambda x, idx=idx: model.evaluate(x)[idx], z),
            want,
            rtol=1e-4,
            atol=1e-5,
        )
    r = lr.replay(lr.Edit(0, False, False).apply(stock()), {"gain": 20, "a": 1}, 19)
    np.testing.assert_allclose(r["split"], [0.1, 0.6])
    assert r["predicted"][-1] == pytest.approx(18.0)


def test_recover_a_missing_decline():
    pytest.importorskip("casadi")
    spec = stock()
    edit = lr.Edit(0, True, False)
    saved = lr.replay(
        edit.apply(spec),
        {"gain": 100.0, "a": 1.0, "decay": 30.0, "pulse_gain": 40.0},
        19,
    )
    d = lr.Bands(np.rint(np.array(saved["predicted"]) * 1e4), np.full(18, 1e9), 0)
    base = {"a": 1.0, "gain": 100.0}
    y = lr.replay(lr.menu(False)[0].apply(spec), base, 19)
    initial = lr.features(d, y["predicted"])
    assert initial["wrong_sign"] == [0]
    result = lr.search(spec, base, d, 19, initial, edit)
    assert result["count"]["mape"] < 0.001
    assert lr.choose({"new": result}, initial).startswith("new/")


def test_experiment_refuses_pending_calls_and_reuses_sealed_fits(tmp_path, monkeypatch):
    import json

    from scripts import run_lifespan_revision as cmd

    pytest.importorskip("casadi")
    table = tmp_path / "counts.tsv"
    d = np.arange(1, 19) * 20 - 10
    d[-1] += 10
    table.write_text(
        "age\tcases\tpy\n" + "".join(f"{i + 1}\t{y}\t100000\n" for i, y in enumerate(d))
    )
    batch = tmp_path / "batch"
    root = tmp_path / "fit"
    cmd.study.prepare(table, batch)
    with pytest.raises(ValueError, match="Incomplete"):
        cmd.experiment(table, root, batch)

    def send(_, body):
        good = body["seed"] == 100
        answer = {
            "interpretation": "rise",
            "hypothesis": "stock",
            "states": [{"name": "x", "meaning": "stock", "initial": "0", "rhs": "1"}],
            "output": "x" if good else "x + unknown",
            "coefficients": "none",
            "prediction": "rise",
        }
        return {
            "model": body["model"],
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(answer)}}
            ],
        }

    api = cmd.study.api
    api.worker.transport.run(
        batch, "http://127.0.0.1:1234", send, read_manifest=api.worker.load_manifest
    )
    result = cmd.experiment(table, root, batch)
    assert result["parents"] == {"p": "p00", "e": "e00"}
    assert result["choices"] == {"p00": "parent", "e00": "parent"}
    assert (root / "split-rates.json").exists()
    monkeypatch.setattr(lr, "search", None)
    assert cmd.experiment(table, root, batch) == result
    with pytest.raises(ValueError, match="Changed"):
        cmd.experiment(table, root, batch, tail=1)


def test_archived_background_is_free_not_fixed_or_counted_twice():
    from scripts import run_lifespan_revision as cmd

    pytest.importorskip("casadi")
    reply = {
        "states": [
            {"name": "x", "initial": "0", "rhs": "1"},
            {"name": "y", "initial": "1", "rhs": "-y"},
        ],
        "output": "x * (1-y)",
    }
    s = lr.ode.specification(reply)
    edited = next(
        v
        for v in lr.gr.shapes(s).values()
        if "** 2" in v["spec"]["formula"]["equations"]["rate"]
        and "x **" not in v["spec"]["formula"]["equations"]["rate"]
    )
    spec = edited["spec"]
    z = lr.menu(True)[0].apply(spec)
    y = lr.replay(z, {"gain": 120, "floor_gain": 10}, 19)
    d = lr.Bands(np.round(np.array(y["predicted"]) * 1e4), np.full(18, 1e9), 0)
    r = cmd._fit({"spec": spec, "term": "1"}, d, cmd.ref.Window(0, 2), lr.gr.factors(s))
    assert r["params"]["floor_gain"] == pytest.approx(10, abs=0.001)


def test_automatic_stock_inventory():
    from scripts import lifespan_stock_search as stock

    rows = stock.candidates()
    assert len(rows) == 36
    for item in rows.values():
        eq = lr.ode.specification(item)["formula"]["equations"]
        assert eq["x"] in {"a", "1", "a - b * x", "a + b * x"}
        assert "x" in eq["rate"]
