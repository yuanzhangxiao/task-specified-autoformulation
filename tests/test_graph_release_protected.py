"""Real optimizer and protected export, including empty and replay paths."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import panel, protected
from tests.test_candidate_fitting import _case
from tests.test_orion_fitting import _custom, _fail


def test_automatic_fit_stops_on_unsupported_text_or_bad_ids(tmp_path):
    _, _, rows = _case()
    r = protected.fit(tmp_path, "A deliberately unsupported task.", rows)
    assert r["route"] == "abstain" and not r["model"]
    with pytest.raises(ValueError, match="issued"):
        protected.predict(r, [inputs(rows[0])])
    rows[0]["trajectory_id"] = "test_1"
    with pytest.raises(ValueError, match="train"):
        protected.fit(tmp_path, "A deliberately unsupported task.", rows)


def test_fit_binds_only_training_rejects_leakage_and_resumes(tmp_path, monkeypatch):
    rows, constructor = _custom(monkeypatch)
    monkeypatch.setitem(protected.POLICY, "parents", 1)
    monkeypatch.setattr(protected.pool, "generate", constructor)
    choice = protected.fit(tmp_path, "public", rows)
    assert choice["route"] == "original" and choice["graph_review"]["admissible"]
    monkeypatch.setattr(protected.pool, "generate", _fail)
    assert choice == protected.fit(tmp_path, "public", rows[::-1])
    assert protected.predict(choice, [inputs(rows[0])])[0]["y"] == pytest.approx(
        rows[0]["targets"]["y"]
    )
    with pytest.raises(ValueError):
        protected.predict(choice, [rows[0]])
    edited = deepcopy(choice)
    edited["model"]["fit"]["parameters"]["a"] = 3.0
    with pytest.raises(ValueError, match="issued"):
        protected.predict(edited, [inputs(rows[0])])
    with pytest.raises(ValueError, match="Empty panel"):
        panel.manifest([])
