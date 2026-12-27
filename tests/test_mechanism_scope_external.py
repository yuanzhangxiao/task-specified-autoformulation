"""Independent assessment cannot widen the selection or drop a failed control."""

import pytest

from scripts.mechanism_scope import external


def panel():
    result = {"verdict": "represented", "reason": "path", "units": {"u": {}}}
    review = {
        "reading": "text",
        "source": "a",
        "curves": "b",
        "previous": None,
        "tasks": {"task": {"blind": result}},
    }
    index = {"equations": "a", "curves": "b", "tasks": {"task": {"k": "blind"}}}
    intro = {
        "initial": True,
        "slot": "k",
        **{k: {"supported": k == "direct"} for k in external.READERS},
    }
    system = {
        "key": "task",
        "initial_review": {"blind": intro},
        "trials": {"k": {"label": "blind"}, "other": {"label": "new"}},
        "table": {"full/primary": {"key": "k"}, "full/reference": {"key": "other"}},
    }
    return review, index, system


def test_separate_selected_from_independent_denominator():
    review, index, s = panel()
    external.bind([s], external.records(review, index, "text"), initial=True)
    out = external.summarize([s])
    assert out["selected"]["full"] == {"represented": 1}
    assert out["summary"]["represented"] == {
        "n": 1,
        "direct": 1,
        "paired": 0,
        "strict": 0,
        "previous": 0,
    }
    assert s["trials"]["other"]["review"]["verdict"] == "unreviewed"


@pytest.mark.parametrize("key", ["source", "curves", "reading", "previous"])
def test_switching_sealed_review_rejected(key):
    review, index, _ = panel()
    review[key] = "changed"
    with pytest.raises(ValueError, match="Different"):
        external.records(review, index, "text")


def test_denominators_and_identity_fail_closed():
    review, index, s = panel()
    with pytest.raises(ValueError, match="Missing"):
        external.bind([s], {}, initial=True)
    source = external.records(review, index, "text")
    with pytest.raises(ValueError, match="unexpected"):
        external.bind([s], source, initial=False)
    external.bind([s], source, initial=True)
    s["table"]["full/primary"] = {"key": "other"}
    with pytest.raises(ValueError, match="Primary"):
        external.summarize([s])
    s["trials"]["other"]["label"] = "blind"
    with pytest.raises(ValueError, match="different fit"):
        external.summarize([s])
    index["tasks"]["task"]["k"] = "replacement"
    with pytest.raises(ValueError, match="Unmatched"):
        external.records(review, index, "text")


def test_old_wording_key_cannot_cross_prediction_locks():
    from scripts.mechanism_scope import audit

    r = {
        "paired": {"predictions": "first", "public": "a"},
        "direct": {"predictions": "second", "public": "b"},
    }
    a = {"key": "key", "earlier": "control", "predictions": "first", "scope": "a"}
    b = a | {"predictions": "second", "scope": "b"}
    with pytest.raises(ValueError, match="reader"):
        audit.align(r, (b, a))
    with pytest.raises(ValueError, match="answer key"):
        audit.align(r, (a, b | {"key": "detour"}))
    audit.align(r, (a, b))
    assert r["direct"]["language"] == b


def test_disentangle_uninterpreted_from_failed_equation():
    from scripts.mechanism_scope import reasons

    supported = {
        "covered": True,
        "supported": True,
        "blocked": [],
        "grade": "supported",
    }
    gap = supported | {"covered": False, "supported": False}
    blocked = {
        "role": "required",
        "property": "shared_loss",
        "source": "y",
        "target": "y",
        "status": "unresolved",
    }
    unknown = gap | {
        "covered": True,
        "grade": "unresolved",
        "blocked": [blocked, blocked | {"property": "accumulation"}],
    }
    result = reasons.describe(
        {
            "a": {"previous": supported, "current": gap},
            "b": {"previous": supported, "current": unknown},
            "c": {"previous": unknown, "current": supported},
            "d": {"previous": unknown, "current": unknown},
        }
    )
    assert result["counts"]["current"] == {
        "incomplete interpretation": 1,
        "insufficient witness": 2,
        "supported": 1,
    }
    assert len(result["lost"]) == 2
    assert len(result["gained"]) == 1 and len(result["gained"][0]["blocked"]) == 2
