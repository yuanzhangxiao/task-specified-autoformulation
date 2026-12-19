"""Exercise bounded transfers and invalid-seed recovery on synthetic training data."""

from copy import deepcopy

import pytest

from autoformalism.research import adaptive_fitting as policy
from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import integrated_recovery
from scripts import run_integrated_training as pipeline
from tests.test_candidate_fitting import _case


def _fit(case, calls):
    with policy.activate():
        r = fitting.fit_candidate(*case, calls_per_start=calls, guarded=True)
    assert not policy.enabled()
    left = r["adaptive"]["unspent"]
    assert all(0 <= x <= calls for x in left)
    assert sum(left) + r["search_calls"] == len(left) * calls
    return r


def test_scope_and_sealed_mode(tmp_path):
    old = pipeline._policy(2, 90, joint=True, guarded=True)
    with pytest.raises(ValueError, match="registered policy"), policy.activate():
        with policy.activate():
            new = pipeline._policy(2, 90, joint=True, guarded=True)
            assert new == old | {"adaptive_fitting": policy.POLICY}
        assert policy.enabled()
        pipeline._fit(tmp_path, "x", "y", {}, {}, old)
    assert not policy.enabled()
    with pytest.raises(ValueError, match="registered policy"):
        pipeline._fit(tmp_path, "x", "y", {}, {}, new)


def test_easy_candidates_keep_exact_ordinary_fit_and_identical_cost():
    case = _case()
    prior = deepcopy(case)
    legacy = fitting.fit_candidate(*case, calls_per_start=90, guarded=True)
    result = _fit(case, 90)
    assert result == legacy | {"adaptive": result["adaptive"]}
    assert result["adaptive"]["start_rescues"] == 0
    assert case == prior
    case[0]["required_inputs"] = ["v"]
    assert _fit(case, 90)["decision"]["action"] == "insufficient_excitation"
    case[1]["graph"]["sources"]["y"].remove("v")
    case[1]["formula"]["equations"]["y"] = "a*d + b*u"
    del case[1]["formula"]["parameters"]["c"]
    assert _fit(case, 90)["search_calls"] == 0
    assert fitting.fit_candidate(*prior, calls_per_start=90, guarded=True) == legacy


def test_unneeded_refit_can_finish_the_ordinary_search():
    case = _case()
    legacy = fitting.fit_candidate(*case, calls_per_start=24, guarded=True)
    result = _fit(case, 24)
    assert not legacy["numerical_agreement"]
    assert result["numerical_agreement"] and not result["protected_needed"]
    assert result["nmse"] < 1e-12
    assert result["adaptive"]["pooled_extra_calls"] > 0
    assert all(r["continuation"]["accepted"] for r in result["attempts"])
    assert all(r["terminal_matches"] for r in result["attempts"])


def test_refit_can_use_unspent_ordinary_calls_without_relaxing_guards():
    case = _case()
    case[2][-1]["targets"]["y"] = [3, 4.5, 6.5, 8]
    original = fitting.fit_candidate(*case, calls_per_start=40, guarded=True)
    result = _fit(case, 40)
    assert result["adaptive"]["protected_extra_calls"] > 0
    assert original["limits"] == result["limits"]
    assert not original["numerical_agreement"] and result["numerical_agreement"]
    assert result["decision"]["action"] == "review_input"
    assert all(
        t["terminal_matches"] and not t.get("violations") for t in result["attempts"]
    )


def test_finer_replay_uses_only_this_start_and_cannot_skip_protection(monkeypatch):
    case = _case()
    first = fitting._Engine.replay

    def resolve(e, record):
        if e.substeps == 2 and record.get("stage") == "pooled":
            record["replay_reasons"] = ["resolution_unverified"]
            return None
        return first(e, record)

    monkeypatch.setattr(fitting._Engine, "replay", resolve)
    result = _fit(case, 12)
    assert result["adaptive"]["pooled_extra_calls"] == 8
    assert result["protected_needed"] and not result["numerical_agreement"]
    assert result["decision"]["action"] == "continue_fit"
    assert [(r["steps"], r["calls"]) for r in result["attempts"]] == [
        (2, 8),
        (4, 4),
        (2, 8),
        (4, 4),
    ]
    assert not result["feedback"]["equation_review_requested"]


def test_rejected_continuation_is_charged_without_erasing_checkpoint(monkeypatch):
    original = fitting._Engine.search

    def interrupted(e, x, w, limit):
        if limit == 8:
            return {
                "stop": "numerical_failure",
                "calls": 3,
                "parameters": None,
                "failures": 3,
                "terminal_matches": False,
            }
        return original(e, x, w, limit)

    monkeypatch.setattr(fitting._Engine, "search", interrupted)
    result = _fit(_case(), 24)
    assert result["adaptive"]["pooled_extra_calls"] == 6
    assert not result["numerical_agreement"]
    for record in result["attempts"]:
        assert not record["continuation"]["accepted"]
        assert record["parameters"] == record["continuation"]["from"]["parameters"]
        assert record["calls"] == 19


def test_retry_is_separate_and_cannot_overdraw_either_start():
    packet = _case()
    first = _fit(packet, 6)
    with policy.activate():
        retry = integrated_recovery.retry(*packet, first, calls_per_start=90)
    assert retry["status"] == "recovered"
    assert retry["search_calls"] + sum(retry["result"]["adaptive"]["unspent"]) == 180
    for calls in (-1, 7):
        with pytest.raises(ValueError, match="per-start"):
            policy.remaining([{"start": 1, "calls": calls}], 6, 2)
    with pytest.raises(ValueError, match="accounting"):
        policy.ledger(first | {"search_calls": first["search_calls"] - 1})
