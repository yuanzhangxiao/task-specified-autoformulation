"""Check training selection, stage boundaries and deterministic resume."""

import pytest

from scripts.hypothesis_expansion import balance_trial as bt
from scripts.latent_predictions import signatures


def test_tied_loss_never_displaces_an_original_candidate():
    def value(n, ws=None):
        return {"nmse": n, "warnings": ws or []}

    baseline = {n: value(1.0 + i) for i, n in enumerate(signatures.OPERATORS)}
    metrics = baseline | {
        "balance_1": value(1 - 1e-13),
        "balance_2": value(0.07),
        "balance_3": value(1e-6, ["domain"]),
    }
    opts = {"plain": ["balance_1", "balance_3"], "guided": ["balance_2"]}
    chosen = bt.select(metrics, opts)
    assert chosen["plain"] == chosen["original"] == "single"
    assert chosen["guided"] == chosen["all"] == "balance_2"
    with pytest.raises(ValueError):
        bt.select(metrics, {"another": ["balance_1"]})


def test_never_mix_fitting_and_issuance():
    for rows, values in ((None, None), ([{}], [1.0, 2.0])):
        with pytest.raises(ValueError, match="Exactly one"):
            bt.call(None, None, {}, rows, values)


def test_response_cannot_change_coefficients_at_issuance(tmp_path, monkeypatch):
    monkeypatch.setattr(bt.system, "bind", lambda *args: None)
    directory = tmp_path / "cache"
    calls = []

    def issue(model, cal, spec, rows, values):
        assert model is None and rows is None
        calls.append(spec)
        return {"optimum": None, "fitted": {"params": [0.0, 0.0]}}

    monkeypatch.setattr(bt, "call", issue)

    def run(p):
        return bt.run_one(
            tmp_path,
            directory,
            "graph",
            {},
            {},
            {"center": 1.0, "amplitude": 2.0},
            {"k": {}},
            {},
            [{"x": 1}],
            {"k": p},
        )

    assert run([0.0, 0.0]) == run([0.0, 0.0])
    assert len(calls) == 1
    with pytest.raises(ValueError, match="Changed parameters"):
        run([0.0, 1.0])
