"""Alternate ports are indistinguishable until the external driver varies."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts import unexcited_paths as sweep
from scripts.closed_response import structure
from tests.test_closed_response_structure import TASK, solution


def parent():
    rows, model = solution(vary=False)
    c = structure.contracts(TASK, rows)
    model["graph"]["ports"] = [[]]
    model["coefficients"].pop("drive0_1")
    return rows, {
        "choices": {"protected": "p"},
        "trials": {"p": {"model": model}},
        "contract": c,
    }


def test_no_identifiability_and_nonzero_effect(monkeypatch):
    monkeypatch.setattr(sweep, "COUNT", 2)
    rows, fitted = parent()
    a = sweep.alternative_set(fitted, rows)
    assert a["max_sd"] == 0 and a["constants"] == {"w": 10}
    assert len(a["alternatives"]) >= 4
    child = a["alternatives"][0]["model"]
    assert a["reference"]["graph"]["ports"] == [[]]
    e = deepcopy(inputs(rows[0]))
    e["inputs"]["w"][-12:] = [10.0001] * 12
    outputs = [sweep.scenario(v, e, a["contract"]) for v in (a["reference"], child)]
    assert outputs[0]["predicted"] != outputs[1]["predicted"]
    assert max(x["gap"] for x in outputs) < 1e-3


def test_refuse_variation_and_occupied_port():
    rows, fitted = parent()
    rows[0]["inputs"]["w"][3] += 1e-12
    with pytest.raises(ValueError):
        sweep.alternative_set(fitted, rows)
    with pytest.raises(ValueError):
        list(sweep.branches(solution()[1], "w"))


def test_replay_rejects_tampering():
    rows, fitted = parent()
    edited = deepcopy(rows[0])
    edited["targets"]["p"][-1] += 1
    with pytest.raises(ValueError):
        sweep.verify_replay(
            [inputs(rows[0])],
            [edited["targets"]],
            fitted["trials"]["p"]["model"],
            {"p": 1, "q": 1},
        )


def test_no_overwriting_parent(tmp_path):
    with pytest.raises(ValueError):
        sweep.run(tmp_path, tmp_path / "previous", [], 1)


def test_refine_without_changing_coefficients(monkeypatch):
    seen = []

    def simulate(m, rows, factor):
        assert m == {"frozen": 1}
        seen.append(factor)
        return [{"y": [0, 1 / factor**3]}]

    monkeypatch.setattr(sweep.dynamics, "simulate", simulate)
    monkeypatch.setattr(sweep.study.replay, "pulse", lambda m, e: {"y": [0, 0]})
    result = sweep.scenario({"frozen": 1}, {}, {"scales": {"y": 1}, "domains": {}})
    assert "failure" not in result and seen == [4, 8, 16]
