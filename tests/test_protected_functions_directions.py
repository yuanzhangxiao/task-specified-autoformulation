"""Independent checks for fixed profiles, timing of invitations and matched reserve."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.function_revision import field, geometry, policy, trials
from scripts.protected_functions import directions, opportunity
from scripts.shape_screen.choice import Panel
from tests.test_function_revision_policy import prepared


def test_one_gain_sums_equal_individual_fits_even_for_absent_driver():
    rng = np.random.default_rng(443)
    sizes = (5, 12, 3, 4)
    residual = rng.normal(size=sum(sizes))
    x = rng.normal(size=(len(residual), 6))
    x[5:, 0] = 0
    x[:, 1] = 0
    adj = Panel(residual, sizes, rng.normal(size=(len(residual), 3)))
    fixed = Panel(residual, sizes, x[:, :0])
    expected = np.column_stack(
        [fixed.scores(x[:, i : i + 1]) for i in range(x.shape[1])]
    )
    np.testing.assert_allclose(directions.single_gain(adj, x), expected, rtol=1e-13)
    with pytest.raises(ValueError, match="directions"):
        directions.single_gain(fixed, x[:-1])


def test_registered_screen_paired_proposals_and_origin_independence(tmp_path):
    prob, old = prepared(lambda x: x**5)
    ledger = trials.Ledger(prob, tmp_path, "checked", False)
    original, site = policy.first(ledger, old)
    assert original["gate"]["ask"]
    winner = policy._at(original, original["incumbent"])
    lib = original | {"selected": winner}
    o = opportunity.review(prob, lib, original)
    assert o.details["scope"] == "ordinary" and o.site.axes == site.axes
    plain = directions.nominate(o.site, lib["slots"], [])
    assert plain["control"] == plain["alternative"]
    candidate = directions.nominate(o.site, lib["slots"], ["T**5", "sin(T)", "1/T"])
    assert plain["control"] == candidate["control"]
    assert 0 < len(plain["control"]) == len(candidate["alternative"]) <= 3
    assert candidate["profile"]["language"]["unusable"] > 0
    assert candidate["new"] > 0
    used = [s["addition"]["term"] for s in original["slots"][1:]]
    for row in candidate["alternative"]:
        assert row["term"] not in used
        field.build(prob.data.brief, old["model"], directions.addition(o.site, row))
        if row["source"] == "language":
            assert row["term"]["operation"] == "T**5"
            assert row["closest_library_cosine"] <= directions.DUPLICATE
    # Deliberately simulate an earlier refusal. No design identifier or answer
    # from an omitted request may be transferred to a function prompt.
    copy = deepcopy(original)
    copy["diagnostic"]["selected"] = None
    copy["gate"] = {"ask": False, "reason": "no_shared_rate_evidence"}
    copy.pop("initial_gate", None)
    copy["slots"] = copy["slots"][:1]
    copy["incumbent"] = copy["anchor"]
    new = opportunity.review(
        prob, copy | {"selected": policy._at(copy, copy["anchor"])}, copy
    )
    assert new.details["scope"] == "broader"
    assert "train_" not in str(new.evidence)
    assert new.evidence["original_stop"] == "no_shared_rate_evidence"
    for v in copy["diagnostic"]["locations"]:
        v["distinct_gain"] = 0
    assert opportunity.review(prob, copy | {"selected": old}, copy).site is None


def test_numerical_failure_never_forces_a_function_request():
    prob, old = prepared(lambda x: x**5)
    report = {
        "original": old,
        "incumbent": old["slot"],
        "slots": [],
        "gate": {"ask": False, "reason": "unresolved_optimization"},
    }
    o = opportunity.review(prob, report | {"selected": old}, report)
    assert o.details["diagnostic"] == "restart" and o.site is None
    assert o.evidence is None and o.details["scope"] == "closed"
    t = prob.data
    trace = geometry.trace(
        field.build(t.brief, old["model"], None),
        t.data,
        np.array(old["result"]["theta"]),
    )
    assert opportunity.fixed_choice(trace, []) == (None, [])
    with pytest.raises(ValueError, match="gate"):
        opportunity.review(prob, {"selected": old, "gate": {}}, report)
