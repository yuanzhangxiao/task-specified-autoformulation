"""The experiment uses all varying inputs, removes exact duplicates and resumes."""

import pytest

from scripts import run_nonlinear_search as trial
from tests.test_nonlinear_response import example


def test_paired_training_and_resume(tmp_path, monkeypatch):
    root = tmp_path / "experiment"
    for task in ["phase_c_first", "phase_c_renamed"]:
        (tmp_path / task).mkdir()
    rows = example()
    for row in rows:
        row["auxiliaries"]["const"] = [1] * 5

    def read(path, split):
        assert split == "train"
        key = "other" if path.name.endswith("renamed") else "u"
        return [dict(r, inputs={key: r["inputs"]["u"]}) for r in rows]

    monkeypatch.setattr(trial.intake.public, "events", read)
    monkeypatch.setattr(trial, "SIZES", (16,))
    monkeypatch.setattr(trial, "MAX_CELLS", 9)
    result = trial.run(root, public=tmp_path)
    assert len(result["cases"]) == 1
    monkeypatch.setattr(trial, "compare", lambda *_: pytest.fail("Unexpected repeat"))
    assert result == trial.run(root, public=tmp_path)
    rows[0]["targets"]["y"][2] += 0.2
    with pytest.raises(ValueError, match="frozen"):
        trial.run(root, public=tmp_path)
