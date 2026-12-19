"""Bounded recovery requires an audited numerical refusal and never waives a ban."""

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import bounded as b


def fixture():
    text = (
        "Predict y. Use measured initial values. u must affect y. Error bound for y=1."
    )
    rows = [
        {
            "trajectory_id": f"train_{i:03}",
            "inputs": {"u": [0.0, 1.0]},
            "time": [0.0, 1.0],
            "targets": {"y": [10.0, v]},
            "covariates": {},
            "auxiliaries": {},
        }
        for i, v in enumerate([10.0, 10.0, 11.8])
    ]
    return text, rows


def test_recover_only_on_bounded_refusal_and_force_guard(tmp_path):
    prompt, rows = fixture()
    previous = b.pipeline.fit(tmp_path / "base", prompt, rows)
    assert previous["route"] == "abstain"
    choice = b.fit(tmp_path / "corrected", previous, prompt, rows)
    assert b.fit(tmp_path / "corrected", previous, prompt, rows[::-1]) == choice
    assert choice["route"] == "warning" and choice["fit_method"] == b.METHOD
    assert choice["passes"]["y"][0]["status"] == "minimum_cost"
    assert b.review(choice, prompt, rows)["verdict"] == "pass"
    assert b.predict(choice, [inputs(rows[0])])[0]["y"] == pytest.approx([10.0, 10.9])
    assert b.review(choice, prompt + " ", rows)["verdict"] == "abstain"
    with pytest.raises(ValueError):
        b.predict(choice, [rows[0]])
    with pytest.raises(ValueError):
        b.predict(choice, [inputs(rows[0])], alternative=1)
    with pytest.raises(ValueError, match="matching"):
        b.fit(tmp_path / "other", previous, prompt + " ", rows)


def test_irreconcilable_error_bound_no_rescue(tmp_path):
    prompt, rows = fixture()
    rows[-1]["targets"]["y"][-1] = 16.0
    previous = b.pipeline.fit(tmp_path / "base", prompt, rows)
    assert previous["action"].startswith("clarify")
    with pytest.raises(ValueError, match="matching"):
        b.fit(tmp_path / "other", previous, prompt, rows)
