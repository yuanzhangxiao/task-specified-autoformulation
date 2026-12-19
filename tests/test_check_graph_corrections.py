"""A numerical probe can invalidate a declared isolation claim, never promote a fit."""

import pytest

from scripts import check_graph_corrections as check
from tests.test_candidate_fitting import _case


def test_replay_probes_frozen_warning_and_verify_graph_and_checkpoint():
    c, s, rows = _case()
    e = check.protected_response._engine(c, s, rows, 100, 2)
    p = s["formula"]["parameters"]
    before = p.copy()
    paths = {k: ["y"] for k in p}
    markers = [["y", "train_1", 2]]
    out = check.probe(e, p, paths, markers)
    assert out["status"] == "measured"
    (row,) = out["groups"]
    assert row["count"] == 1
    assert row["reachable"] == row["isolated"]
    shot = row["reachable"]
    assert shot["status"] == "replayed"
    assert shot["after"] < shot["before"]
    assert shot["step_norm"] <= 0.1 + 1e-10
    assert before == p
    with pytest.raises(ValueError, match="outside graph"):
        check.probe(e, p, {k: [] for k in p}, markers)
    with pytest.raises(ValueError, match="Outside"):
        check.probe(e, p, paths, [["y", "train_1", 99]])
    with pytest.raises(ValueError, match="fixed"):
        check.probe(e, p | {"c": 432}, paths, markers)


def test_uncertain_derivatives_abstain(monkeypatch):
    def uncertain(e, x, u, data):
        data["reasons"].append("grid_disagreement")

    monkeypatch.setattr(check.fit_information, "_columns", uncertain)
    c, s, rows = _case()
    e = check.protected_response._engine(c, s, rows, 100, 2)
    result = check.probe(e, s["formula"]["parameters"], {}, [["y", "train_1", 2]])
    assert result["status"] == "derivatives_unresolved"
    assert "groups" not in result


def test_fixed_output_floor_applies_only_to_given_parameter_block():
    loss = {"a": 0.03, "b": 0.06, "c": 0.12}
    reach = {"driver": ["a", "b"], "local": ["c"], "extra": ["c"]}
    cert = check.block_floor(loss, reach, ["local", "extra"])
    assert cert["unchanged_outputs"] == ["a", "b"]
    assert cert["nmse_floor"] == pytest.approx(0.03)
    assert check.block_floor(loss, reach, ["driver", "extra"])["nmse_floor"] == 0
    assert check.block_floor(loss, reach, [])["nmse_floor"] == pytest.approx(0.07)
    with pytest.raises(KeyError):
        check.block_floor(loss, reach, ["unknown"])
