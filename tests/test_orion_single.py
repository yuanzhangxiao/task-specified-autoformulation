"""Single-event eligibility, coverage and outcome separation checks."""

import pytest

from scripts.orion_single import train


def test_preserves_order_and_omits_only_requested_rows():
    rows = [
        {"trajectory_id": k, "y": i} for i, k in enumerate(("unstable", "second", "a"))
    ]
    result = train.complements(rows)
    assert result["second"] == [rows[0], rows[2]]
    assert all(len(r) == 2 for r in result.values())
    with pytest.raises(ValueError, match="Distinct portable"):
        train.complements([*rows, rows[0]])
    with pytest.raises(ValueError, match="Distinct portable"):
        train.complements([*rows, {"trajectory_id": "../trial"}])


def test_independent_contract_and_training_identity(monkeypatch, tmp_path):
    rows = [
        {"trajectory_id": k, "y": i} for i, k in enumerate(("red", "green", "blue"))
    ]
    monkeypatch.setattr(train.release, "packet", lambda _p: ("public", rows))
    monkeypatch.setattr(
        train.cold,
        "scope",
        lambda _, r: ({"excluded": "no oscillation"}, {})
        if r[0]["y"] == 0
        else ({"mode": "whole"}, {}),
    )
    first, work = train.roster(tmp_path)
    rows[1]["y"] = -9
    second, _ = train.roster(tmp_path)
    assert first["jobs"]["green"] == second["jobs"]["green"]
    assert first["jobs"]["red"] != second["jobs"]["red"]
    assert train.receipt(tmp_path, first["jobs"]["green"], work["green"]) == {
        "failure": "no oscillation"
    }
    with pytest.raises(ValueError, match="Different retained"):
        train.receipt(tmp_path, first["jobs"]["red"], work["red"])


def test_prediction_lock_and_no_omitted_outcomes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.orion_single import panel

    row = {
        "trajectory_id": "train_042",
        "inputs": {"stimulus": [0.0, 2.0, 2.0]},
        "targets": {"signal": [1.0, -1.0, 4.0]},
        "time": [0.0, 1.0, 2.0],
        "covariates": {},
        "auxiliaries": {},
    }

    def predict(_model, request):
        assert "targets" not in request and "trajectory_id" not in request
        return {"signal": [request["initial"]["signal"], 1.0, 0.0]}

    monkeypatch.setattr(panel.model, "predict", predict)
    monkeypatch.setattr(
        train, "read", lambda *args: ("pin", {}, {"train_042": {"model": {}}})
    )
    monkeypatch.setattr(panel.release, "packet", lambda *_: ("", [row]))
    monkeypatch.setattr(panel, "identity", lambda: "frozen")
    a = SimpleNamespace(root=tmp_path, public=tmp_path / "else", stage="score")
    with pytest.raises(FileNotFoundError):
        panel.lock_predictions(a)
    a.stage = "issue"
    receipt = panel.lock_predictions(a)
    row["targets"]["signal"][1] = 1e9
    a.stage = "score"
    assert receipt == panel.lock_predictions(a)
    row["inputs"]["stimulus"][1] = 3.0
    with pytest.raises(ValueError, match="Unexpected receipt"):
        panel.lock_predictions(a)


def test_two_denominators_and_mandatory_coverage():
    from scripts.orion_single import panel

    scores = panel.rescale(0.5, 2.0, 4.0)
    assert scores == {"subset_nmse": 0.5, "common_nmse": 0.125, "mse": 2.0}
    with pytest.raises(ValueError, match="Invalid scales"):
        panel.rescale(0.3, 1.0, 0.0)
    good = {k: scores | {"dop853_gap_sd": 0.0} for k in panel.ARMS}
    partial = good | {"single": {"failure": "missing evidence"}}
    result = panel.aggregate({"a": good, "b": partial})
    assert result["single"] == {"covered": 1, "expected": 2}
    assert result["event"]["common_nmse"]["mean"] == 0.125
    assert result["group"]["subset_nmse"]["worst"] == 0.5
    assert (
        panel.issue({"failure": "missing evidence"}, {})["failure"]
        == "missing evidence"
    )


def test_fixed_informed_check_never_calls_optimizer_or_predicts_elsewhere(monkeypatch):
    from scripts.orion_single import feasibility as fresh

    rows = [{"id": "kept"}]
    model = {"label": "fixed"}
    parent = {"label": "clean"}
    history = {"decay": 1.0}

    class Grid:
        def loss(self, p):
            return 1.0

    class Judge:
        sim = Grid()

    def measures(m, observations, _sim):
        assert observations == rows
        loss = 0.04 if m == model else 0.08
        return {
            "nmse": loss,
            "dop853_nmse": loss,
            "coarse_nmse": loss,
            "risk": loss,
            "output_sd": 2.0,
        }

    monkeypatch.setattr(
        fresh.solve, "context", lambda *_: ([], ("x", "y", {}, [], [], history))
    )
    monkeypatch.setattr(
        fresh.change,
        "seed",
        lambda *_: {"start": [1.0], "projected": [], "decay_shift": 0.0},
    )
    monkeypatch.setattr(fresh.model.search, "Judge", lambda *_: Judge())
    monkeypatch.setattr(
        fresh.model.search, "refine", lambda *_: pytest.fail("Unexpected refit")
    )
    monkeypatch.setattr(fresh.measure, "fitting", measures)
    monkeypatch.setattr(fresh.solve, "certify", lambda *_: {"model": model})
    item = fresh.retained(rows, parent, model, 4.0)
    assert (
        item["better_loss"] and item["better_risk"] and item["witness_common"] == 0.01
    )
    monkeypatch.setattr(fresh.solve, "certify", lambda *_: {"failure": "mesh"})
    bad = fresh.retained(rows, parent, model, 4.0)
    assert "better_loss" not in bad and bad["failure"] == "mesh"
