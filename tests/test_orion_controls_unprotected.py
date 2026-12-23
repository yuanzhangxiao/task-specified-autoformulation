"""Check the isolated shape ablation with synthetic admission records only."""

from copy import deepcopy

import pytest

from scripts.coupled_revision import trial
from scripts.orion_controls import unprotected
from scripts.protected_rehearsal import (
    connected,
    frontier,
    policy,
    run,
    search,
    shapes,
)
from tests.test_protected_rehearsal_frontier import _item
from tests.test_protected_rehearsal_policy import _review


def _examples():
    old = _review()
    old["report"]["shapes"] = [
        {"row": 0, "output": 0, "tests": {"end": {"ok": True, "observed": 2.0}}}
    ]
    old["report"]["landmarks"] = [
        {"trajectory_id": "a", "target": "d", "reversal_retained": True}
    ]
    new = deepcopy(old)
    new["report"]["shapes"][0]["tests"]["end"]["ok"] = False
    new["report"]["nmse"] = new["check_nmse"] = 0.0098
    return old, new


def test_checkpoint_veto_only_and_still_validate_measured_tests():
    old, new = _examples()
    refs = [{"review": old}]
    candidate = {"id": "edited", "review": new}
    row = {
        "slot": {"audits": [{"id": "edited", "violations": []}]},
        "admitted": [candidate],
    }
    assert search.screen_slot(row, refs)[1] == []
    with unprotected._without_veto():
        assert search.screen_slot(row, refs)[1] == [candidate]
        new["report"]["shapes"][0]["tests"]["end"]["observed"] = 3
        with pytest.raises(ValueError, match="definition"):
            search.screen_slot(row, refs)


def test_focus_still_requires_two_grids_and_all_nonshape_checks():
    old, new = _examples()
    refs = [{"review": old}]
    focus = old["report"]["contrasts"]["pairs"][0]
    new["report"]["contrasts"]["pairs"][0].update(adequate=True, predicted=1.9)
    new["coarse_adequate"] = True
    assert policy.guard(new, refs, focus=focus) == ["feature/0/0/end"]
    with unprotected._without_veto():
        assert not policy.guard(new, refs, focus=focus)
        new["coarse_adequate"] = False
        new["problems"] = ["graph_invalid"]
        new["report"]["landmarks"][0]["reversal_retained"] = False
        new["report"]["events"]["a"]["d"] = 0.02
        new["report"]["repeated"] = [
            {
                "trajectory_id": "b",
                "target": "d",
                "kind": "low",
                "index": 1,
                "error": -1,
            }
        ]
        new["check_nmse"] = 0.02
        new["report"]["contrasts"]["pairs"][0]["adequate"] = False
        assert {
            "coarse_response",
            "missed_response",
            "graph_invalid",
            "reversal/a/d",
            "new_signed_miss",
            "worst/d",
            "rescue_loss",
        } <= set(policy.guard(new, refs, focus=focus))


def test_simplification_keeps_the_response_subset_even_after_exception():
    options = [
        _item("lost_response", 0.0102, False, False, None),
        _item("lost_shape", 0.0101, True, False, "direct"),
        _item("best", 0.01, True, True, "both"),
    ]
    original = shapes.lost
    before = frontier.inspect(options)
    assert before["features"]["choice"] == "best"
    with pytest.raises(RuntimeError, match="Overlapping"), unprotected._without_veto():
        during = frontier.inspect(options)
        assert during["features"]["choice"] == "lost_shape"
        assert during["simple"]["choice"] == "lost_response"
        with unprotected._without_veto():
            pytest.fail("nested patch")
    assert shapes.lost is original
    assert frontier.inspect(options) == before


def test_select_accounts_for_both_phases_and_rechecks_cached_hits(
    tmp_path, monkeypatch
):
    old, new = _examples()
    slot = {"tag": "refit0-slot0", "calls": 2, "status": "stop", "audits": []}
    route = dict(slot, tag="focused0", audits=[{}], integrations=3)
    calls = []

    def build():
        calls.append(1)
        assert not policy.guard(new, [{"review": old}])
        record = {"review": old}
        result = {
            "rule": {"choice": "sample"},
            "graph": {},
            "slots": [route],
            "metrics": {},
            "start_report": old["report"],
            "report": new["report"],
            "effort": run.budget([slot, route]),
            "recovery": {"outcome": "refit_repaired", "refit": {}, "graph": None},
        }
        return {
            "prefix": {
                "slots": [slot],
                "stages": {"parent": record, "expanded": record},
                "grid": {},
                "profiles": {},
            },
            "result": result,
        }

    def synthetic(study, proof, folder, key):
        return trial.save(folder, "synthetic", key, build)

    monkeypatch.setattr(connected, "select", synthetic)
    args = (object(), {}, tmp_path)
    out = unprotected.select(*args, "arm")
    assert out == unprotected.select(*args, "arm")
    assert calls == [1]
    assert out["details"]["features"]["parent_to_final"]["lost_checks"] == [
        "feature/0/0/end"
    ]
    assert [s["audits"] for s in out["slots"]] == [0, 1]
    assert sum(s["calls"] for s in out["slots"]) == 4
    with pytest.raises(ValueError, match="plan"):
        unprotected.select(*args, "changed")
    assert policy.guard(new, [{"review": old}]) == ["feature/0/0/end"]


def test_ineligible_preserves_original_route(tmp_path):
    class Unresolved:
        def grid(self):
            raise ArithmeticError("unresolved")

    for study in (None, Unresolved()):
        result = unprotected.select(study, {}, tmp_path, "demo")
        assert not result["eligible"] and not result["slots"]
        assert result["rule"] is None and result["reason"]
