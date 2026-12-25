"""Only compare saved traces. Neither fitting nor new forecasting is needed."""

from copy import deepcopy

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import attribution as audit
from scripts.transfer_hybrid import records, train
from scripts.transfer_hybrid.modes import Term


def _trace(sponsor=False):
    pool = []
    for slot in range(1, 7):
        origin = 1 if sponsor and slot == 5 else 0
        t = Term(f"x{slot}", "cascade" if origin else "lag").record()
        candidate = {
            "terms": [t],
            "origins": [origin],
            "selection": 0.1 if origin else 0.05,
            "cost": 3 if origin else 2,
        }
        pool.append(
            {"initial": t, "sponsor": origin, "candidate": candidate, "slot": slot}
        )
    claims = [{"id": 1, "specified": 2, "match": False}] if sponsor else []
    return {
        "fits": pool,
        "pick": pool[4]["candidate"],
        "null": {"terms": []},
        "predictions": [{"claims": claims}],
    }


def test_structure_preserves_multiplicity_and_map_position():
    a, b = Term("x1", "lag", "X^2"), Term("x2", "cascade")

    def sig(*terms):
        return audit.structure({"terms": [t.record() for t in terms]})

    assert sig(a, b) == sig(b, a.unit(rate=0.2))
    assert sig(a, b) != sig(a.unit(after=True), b)
    assert sig(a, b) != sig(a, a, b)


def test_distinguish_search_loss_from_result_of_fitting():
    d, trial = _trace(), _trace(True)
    row = audit.audit_pair(d, trial)
    assert row["first_missing"] == {
        "reason": "displaced",
        "rank": 5,
        "slot": 5,
        "term": 1,
    }
    assert not row["had_control_structure"]
    assert row["control_dominates_inside_training"]
    claim = row["invited_and_retained"][0]
    assert claim["absent_from_control_fits"] and claim["agrees"] is False
    alt = deepcopy(d)
    alt["fits"][4]["candidate"]["terms"] = [Term("x5", "lag", rate=0.2).record()]
    changed = audit.audit_pair(d, alt)
    assert changed["had_control_structure"]
    assert changed["first_missing"]["reason"] == "same_edit"
    assert audit.divergence(d, d) is None
    trial["predictions"][0]["claims"].clear()
    with pytest.raises(ValueError, match="prediction"):
        audit.retained(d, trial)
    with pytest.raises(ValueError, match="prefix"):
        audit.divergence({**d, "fits": []}, trial)


def test_other_greedy_parent_does_not_count_as_direct_displacement():
    d, trial = _trace(), _trace()
    for policy, j in [(d, 4), (trial, 0)]:
        parent = policy["fits"][j]["candidate"]["terms"]
        slot = deepcopy(policy["fits"][1])
        slot["candidate"]["terms"] = parent + slot["candidate"]["terms"]
        slot["slot"] = 7
        policy["fits"].append(slot)
        policy["pick"] = slot["candidate"]
    assert audit.divergence(d, trial) == {
        "reason": "different_parent",
        "term": 2,
        "slot": 7,
        "rank": 1,
    }


def test_audit_reuses_only_pinned_scores_and_candidates(tmp_path):
    def seal(name, payload):
        return ids.write(tmp_path / name, payload)[ids.DIGEST]

    (tmp_path / "decisions").mkdir()
    p = {k: _trace(k.startswith("LF")) for k in train.POLICIES}
    d = seal("decisions/a.json", {"context": {"case": "a"}, "primary": p})
    decisions = seal("decisions.json", {"results": {"a": d}})
    answers = {k: {"score": {"mean": 0.2 if k.startswith("LF") else 0.1}} for k in p}
    scores = seal(
        "scores.json", {"cases": {"a": {"answers": answers}}, "decisions": decisions}
    )
    pin = seal("summary.json", {"scores": scores})
    result = audit.analyze(tmp_path, pin)
    assert audit.analyze(tmp_path, pin) == result
    stats = ids.read(tmp_path / "attribution.json", result)["counts"]
    n = len(records.SEEDS)
    assert stats["L"]["with_control_structure"] == {"tie": n}
    assert stats["LF"]["loss_prefixes"] == {"displaced_5": n}
    assert stats["LF"]["agree"] == 0 and stats["LF"]["specified"] == n
    assert stats["LF"]["new_path"] == {"higher": n}
    with pytest.raises(ValueError, match="commitment"):
        audit.analyze(tmp_path, "0" * 64)
