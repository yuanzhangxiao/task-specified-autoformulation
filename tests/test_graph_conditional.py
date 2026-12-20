"""Admit a common response only for a nonempty graph family on a constant input."""

from copy import deepcopy

import pytest

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_choice import conditional as scoped
from tests.test_unexcited_paths import parent


def setup(monkeypatch):
    rows, option = parent()
    trial = option["trials"]["p"]
    trial["audit"] = scoped.audit.check(option["contract"], trial["model"])
    trial["metrics"] = {"domains": []}
    monkeypatch.setattr(scoped.paths, "COUNT", 2)
    monkeypatch.setattr(scoped.selection, "compact", lambda *_: {"strict": True})
    return rows, option


def test_conditional_identification_on_each_actual_request(monkeypatch):
    rows, option = setup(monkeypatch)
    group = scoped.family(option, rows, {})["family"]
    design = deepcopy(inputs(rows[0]))
    design["initial"][next(iter(design["initial"]))] += 0.1

    def baseline():
        return {
            "design": content_hash(design),
            "methods": {"selected": "previous"},
            "attempts": {},
        }

    event = baseline()
    scoped.apply(group, event, design)
    assert event["conditional"]["status"] == "invariant"
    assert not event["conditional"]["gain_identified"]
    assert event["methods"]["selected"] == "common_prediction"
    for trial in group["alternatives"]:
        actual = scoped.dynamics.simulate(trial["model"], [design])[0]
        assert actual == event["attempts"]["common_prediction"]["predicted"]
    design["inputs"]["w"][4] += 1e-10
    with pytest.raises(ValueError, match="conditional request"):
        scoped.apply(group, event, design)
    event = baseline()
    scoped.apply(group, event, design)
    assert event["conditional"]["status"] == "unidentified_change"
    assert event["methods"]["selected"] == "previous"
    assert event["unsupported_input_changes"] == ["w"]
    assert not event["attempts"]


def test_family_rejects_one_gain_or_loss_of_guarantee(monkeypatch):
    rows, option = setup(monkeypatch)
    body = option["trials"]["p"]
    original = scoped.paths.alternative_set(option, rows)
    original["alternatives"] = original["alternatives"][:1]
    monkeypatch.setattr(scoped.paths, "alternative_set", lambda *_: original)
    assert scoped.family(option, rows, {})["reason"] == "no_shared_family"
    monkeypatch.setattr(scoped.selection, "compact", lambda *_: {"strict": False})
    assert scoped.family(option, rows, {})["reason"] == "training_protection"
    rows[0]["inputs"]["w"][-1] += 1
    assert scoped.family(option, rows, {})["reason"] == "requires_one_zero_port"
    body["audit"] = {}
    with pytest.raises(ValueError, match="audit"):
        scoped.family(option, rows, {})


def test_unrelated_refusals_unchanged(tmp_path):
    prior = {"choice": {"reason": "inconsistent_domains"}}
    assert (
        scoped.resolve(tmp_path, tmp_path, (), prior)["reason"]
        == "unchanged_previous_choice"
    )


def test_unmodified_cases_require_same_parent_and_code(tmp_path, monkeypatch):
    earlier = tmp_path / "prior"
    earlier.mkdir()
    root = tmp_path / "secondary"
    original = {
        "artifact_sha256": "first",
        "choice": {"reason": "unchanged_public_policy"},
    }
    monkeypatch.setattr(scoped, "previous", lambda _: ((), original))
    saved = scoped.review(root, earlier)
    assert saved["reason"] == "unchanged_previous_choice"
    assert saved == scoped.review(root, earlier)
    monkeypatch.setattr(
        scoped.bindings,
        "predict",
        lambda *_: {"choice": "first", "forecasts": [{"a": 1}]},
    )
    forecast = scoped.predict(root, earlier, [{}])
    assert forecast["forecasts"] == [{"a": 1}]
    assert forecast["new_hypotheses"] == "unresolved"
    monkeypatch.setattr(scoped.bindings, "predict", lambda *_: {"choice": "second"})
    with pytest.raises(ValueError):
        scoped.predict(root, earlier, [{}])


def test_do_not_promote_an_invalid_common_response(monkeypatch):
    rows, option = setup(monkeypatch)
    g = scoped.family(option, rows, {})["family"]
    design = inputs(rows[0])
    item = {
        "design": content_hash(design),
        "methods": {"selected": "existing"},
        "attempts": {},
    }
    monkeypatch.setattr(
        scoped.issue,
        "_attempt",
        lambda *_: {"status": "forecast", "warnings": ["out of range"]},
    )
    scoped.apply(g, item, design)
    assert item["methods"]["selected"] == "existing"
    assert item["conditional"]["status"] == "numerical_fallback"
