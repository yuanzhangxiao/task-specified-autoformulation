"""End-to-end graph search from public inputs only, including resume."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import portable
from tests.test_graph_release_construct import PROMPT, records


def test_automatic_extension_predicts_after_restart(tmp_path, monkeypatch):
    r = records(pattern="product")
    text = PROMPT + " u must affect y. v must affect y. Gaussian SD for y = 0.01."
    choice = portable.fit(tmp_path, text, r[:-1])
    assert choice["route"] == "original"
    assert choice["work"]["revised"] == ["y"]
    assert choice["model"]["display"][0].startswith("y = y(0)")
    assert "joint" in choice["assessment"]["targets"]["y"]["statements"]
    pred = portable.predict(choice, [inputs(r[-1])])[0]["y"]
    np.testing.assert_allclose(pred, r[-1]["targets"]["y"], atol=1e-10)
    with pytest.raises(ValueError, match="initial"):
        portable.predict(choice, [r[-1]])
    assert (tmp_path / "assessment.json").exists()
    monkeypatch.setattr(portable, "_search", lambda *x: pytest.fail("refitted"))
    assert portable.fit(tmp_path, text, list(reversed(r[:-1]))) == choice
    with pytest.raises(ValueError, match="frozen artifact"):
        portable.fit(tmp_path, text, r)
    with pytest.raises(ValueError, match="issued"):
        portable.predict(choice | {"engine": "other"}, [inputs(r[-1])])


def test_two_explanations_respond_differently_when_decoupled(tmp_path):
    r = records(same=True)
    result = portable.fit(tmp_path, PROMPT, r)
    assert result["route"] == "warning"
    assert len(result["alternatives"]) == 1
    event = inputs(records()[2])
    first = portable.predict(result, [event])[0]
    second = portable.predict(result, [event], alternative=1)[0]
    assert first != second
    with pytest.raises(ValueError, match="hypothesis"):
        portable.predict(result, [event], alternative=2)
    other = deepcopy(result)
    other["model"]["equations"][0]["gains"][0] += 0.1
    with pytest.raises(ValueError, match="issued"):
        portable.predict(other, [event])


def test_unknown_text_conflict_and_bad_rows(tmp_path):
    r = records()
    v = portable.fit(tmp_path / "unknown", PROMPT + " Malformed instruction.", r)
    assert v["route"] == "abstain" and v["stage"] == "interpretation"
    with pytest.raises(ValueError, match="issued"):
        portable.predict(v, [inputs(r[0])])
    for row in r:
        row["inputs"]["v"] = [0.0] * 17
    v = portable.fit(
        tmp_path / "ban", PROMPT + " u cannot affect y. Error bound for y = .01.", r
    )
    assert v["route"] == "abstain"
    assert "impossible" in v["evidence"] and v["work"]["fits"] == 0
    r[0]["trajectory_id"] = "val_010"
    with pytest.raises(ValueError, match="unique train"):
        portable.fit(tmp_path / "bad", PROMPT, r)


def test_dynamic_domain_checks_and_presentation(tmp_path):
    r = records(pattern="memory")
    choice = portable.fit(tmp_path, PROMPT + " y must remain positive.", r)
    assert choice["model"]["display"][0].endswith(" = 0")
    event = inputs(r[0])
    event["inputs"]["u"] = [-1000.0] * 17
    with pytest.raises(ValueError, match="domain"):
        portable.predict(choice, [event])


def test_static_covariate_can_drive_a_filter(tmp_path):
    r = records()
    for i, row in enumerate(r):
        row["covariates"] = {"dose": float(i)}
        row["targets"]["y"] = (2.0 + i * np.array(row["time"])).tolist()
    result = portable.fit(tmp_path, PROMPT + " dose must affect y.", r)
    assert result["model"]["equations"][0]["terms"] == [["linear", ["dose"], 0]]
    assert portable.predict(result, [inputs(r[3])])[0]["y"][-1] == pytest.approx(5.0)
