"""Single-packet calibration cannot promote a new scientific interpretation."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_choice import __main__ as cli
from scripts.graph_gains import driver
from tests.test_graph_gains_revision import arguments


def test_other_families_preserve_selection_and_fail_closed(tmp_path, monkeypatch):
    base = {"decision": {"scientific_report": {"previous": "immutable"}}}
    record = {"name": "cycle", "public": "p", "artifact_sha256": "base"}
    monkeypatch.setattr(driver, "parent", lambda _: (base, {}, record))
    monkeypatch.setattr(
        driver.policy, "one", lambda *_: {"methods": {"selected": "threshold"}}
    )
    assert cli.strategy(tmp_path) is driver.policy
    d = driver.review(tmp_path)
    assert not d["fit"]
    assert cli.strategy(tmp_path) is driver
    payload = driver.predict(tmp_path, [{}])
    assert payload["forecasts"][0]["methods"]["selected"] == "threshold"
    assert payload["new_hypotheses"] == "unresolved"
    assert payload["base_assessment"] == base["decision"]["scientific_report"]
    with pytest.raises(ValueError, match="input-only"):
        driver.predict(tmp_path, [])
    record["public"] = "different"
    with pytest.raises(ValueError):
        driver.predict(tmp_path, [{}])
    (tmp_path / cli.intervals.FOLDER).mkdir()
    with pytest.raises(ValueError, match="Conflicting"):
        cli.strategy(tmp_path)


def test_protected_recovery_uses_only_the_saved_fit(tmp_path, monkeypatch):
    opt, chosen, rows = arguments()
    chosen.update(public=content_hash(["q", rows]), artifact_sha256="earlier")
    base = {"decision": {"scientific_report": {}}}
    monkeypatch.setattr(driver, "parent", lambda _: (base, opt, chosen))
    monkeypatch.setattr(driver.prepare, "source", lambda _: ("q", rows))
    proof = driver.review(tmp_path)
    assert proof["choice"]["use"] == "driver-0-dynamic"
    fitted = driver.revision.load(
        tmp_path / driver.FOLDER / "constrained", proof["fit"]
    )
    qs = [inputs(r) for r in rows]
    original = driver.revision.issue_one(fitted, qs[0])
    earlier = {
        "methods": {"selected": "compact"},
        "design": original["design"],
        "attempts": {"compact": original["attempts"]["parent"]},
    }
    monkeypatch.setattr(driver.policy, "one", lambda *_: deepcopy(earlier))
    monkeypatch.setattr(
        driver.revision, "refine", lambda *_a, **_k: pytest.fail("unexpected fit")
    )
    expected = driver.predict(tmp_path, qs[:1])["forecasts"][0]
    assert expected["methods"]["selected"] == "protected_gain"
    assert expected["methods"]["before_input_review"] == "compact"
    assert (
        expected["attempts"]["protected_gain"]
        == original["attempts"][original["selected"]]
    )
    with pytest.raises(ValueError, match="same parent"):
        driver.predict(tmp_path, qs[1:])

    def failure(*a):
        raise ArithmeticError("integration")

    monkeypatch.setattr(driver.revision, "alternative", failure)
    item = driver.predict(tmp_path, qs[:1])["forecasts"][0]
    assert item["methods"]["selected"] == "compact" and item["gain_fallback"]
    opt["contract"]["scales"]["extra"] = 1.0
    with pytest.raises(ValueError, match="gain-fit inputs"):
        driver.predict(tmp_path, qs[:1])
