"""Test the offline experiment independently of untracked model archives."""

import numpy as np
import pytest

from scripts import run_specification_evidence as study


def test_scoring_excludes_initial_and_removes_shared_offset():
    times = [np.arange(3.0), np.arange(4.0)]
    blocks = [np.column_stack((0 * t, t**2, t * 0 + 1)) for t in times]
    y = [t**2 + 10 for t in times]
    kwargs = {"sigma": 1, "length_fraction": 0.1, "positive": True, "illustrate": True}
    result = study.score(blocks, times, y, **kwargs)
    assert result["status"] == "distinguishable"
    assert result["score"] == pytest.approx(result["information"])
    for e in result["events"]:
        np.testing.assert_allclose(e["adjusted_observed"], e["adjusted_effect"])
    y[0][0] = 9235
    assert result == study.score(blocks, times, y, **kwargs)
    with pytest.raises(ValueError):
        study.score(blocks, times, [y[1], y[0]], **kwargs)


def test_resume_and_reject_stale_handoff(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        study.run(tmp_path, None, tmp_path)
    out = study.run(tmp_path, None, None)
    assert out["comparisons"] == {}
    assert study.run(tmp_path, None, None) == out
    monkeypatch.setattr(study, "SPREAD", (0.5,))
    with pytest.raises(ValueError, match="frozen artifact differs"):
        study.run(tmp_path, None, None)


def test_control_report_and_wrong_plan(tmp_path):
    pytest.importorskip("matplotlib")
    from scripts.report_specification_evidence import render

    result = study.run(tmp_path, None, None)
    html = render(tmp_path)
    assert result["artifact_sha256"] in html
    assert "data:image/png;base64," in html
    assert "Six questions" not in html
    (tmp_path / "plan.json").write_text((tmp_path / "results.json").read_text())
    with pytest.raises(ValueError, match="Wrong evidence plan"):
        render(tmp_path)
