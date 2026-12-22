"""Check the numerical archive against freshly recomputed audits for all stages."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.coupled_revision import numeric
from scripts.protected_rehearsal import __main__, audit, predict, run
from tests.test_protected_rehearsal_nominate import example


def solved(tmp_path, monkeypatch, kind):
    s, _, proof, b, _ = example(kind)
    s.expected = np.split(numeric.replay(s.team, b["model"], 8).y, len(s.rows))
    result = run.select(s, proof, tmp_path, "plan")
    assert result["status"] == "assessed"
    assert result["recovery"]["outcome"] == "graph_repaired"
    requests = [inputs(r) for r in s.rows]
    result.update(events=[r["trajectory_id"] for r in s.rows], evidence=proof)

    def resolver(record, events):
        assert record == s.record and events == requests
        return s.team

    monkeypatch.setattr(predict.system.System, "load", resolver)
    settings = predict.rule(result, "final")
    team, _ = predict.bind(s.record, settings, proof, requests)
    pred, _ = predict.simulate(s.record, team, settings, requests, s.scales)
    rows = [{"predicted": v, "fallback": False, "flags": {}} for v in pred]
    return result, s.record, s.rows, s, requests, rows, proof


@pytest.mark.parametrize("kind", ["direct", "lag"])
def test_independent_integrator_and_equations(tmp_path, monkeypatch, kind):
    args = solved(tmp_path, monkeypatch, kind)
    info = audit.assess(*args)
    assert info["score_gap"] < 1e-11
    assert info["detail"]["single_event_gap_sd"] < 1e-11
    assert info["detail"]["unique_replays"] >= 2
    assert info["detail"]["equations"]["final"]["input_binding"]["name"] == "b"
    assert info["reports"]["parent"]["nmse"] > info["reports"]["final"]["nmse"]
    assert info["models"]["final"]["route"]["kind"] == kind
    assert max(x["agreement_sd"] for x in info["detail"]["stats"].values()) <= 1e-5
    # A changed forecast, even if finite, is not the model's prediction.
    x = deepcopy(args[5])
    x[0]["predicted"]["height"][4] += 0.01
    with pytest.raises(ArithmeticError, match="Portable"):
        audit.assess(*args[:5], x, args[6])


def test_cli_and_replay_do_not_allow_overwriting_inputs(tmp_path):
    req = tmp_path / "design.json"
    with pytest.raises(SystemExit):
        __main__.main(
            [
                "predict",
                "--model",
                str(tmp_path / "case"),
                "--requests",
                str(req),
                "--out",
                str(req),
                "--expected",
                "unused",
            ]
        )
    with pytest.raises(SystemExit):
        __main__.main(
            [
                "run",
                "--root",
                str(tmp_path),
                "--public",
                str(tmp_path),
                "--workers",
                "0",
            ]
        )
    with pytest.raises(ValueError, match="stage"):
        predict.rule({}, "unaudited")
