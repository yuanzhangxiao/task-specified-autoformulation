"""The complete-equation control never changes a response or a role."""

import pytest

from scripts.hypothesis_expansion import balance, open_audit, open_trial


def test_only_exact_balances_are_nominated():
    clue = {
        "onset": "flat_tangent",
        "doubling": "less_than_twice",
        "after": "declining",
    }
    db = {
        "roles": {"foo": {}, "bar": {}},
        "slots": [{"role": r, "claim": clue} for r in ("foo", "bar")],
    }
    answers = {
        k: {"status": "proposed", "row": {"rate": term, "output": "z**2"}}
        for k, term in (("p", "g*x-z**3"), ("q", "x-z**3"))
    }
    inputs = [{"slot": 0, "request": "p"}, {"slot": 1, "request": "q"}]
    result = open_audit.inspect(db, inputs, answers) | {"answers": answers}
    prepared = open_trial.proposals(result, db, {})
    name = prepared["groups"]["foo"][0]["slots"][0]
    spec = {"loss": "v**3", "readout": "v**2", "drive": "v"}
    assert balance.parse(prepared["library"][name]) == balance.parse(spec)
    assert prepared["groups"]["bar"][0]["slots"] == [None, None]
    assert open_trial.proposals(result, db, {name: spec})["library"] == {name: spec}
    with pytest.raises(ValueError, match="Different balance"):
        open_trial.proposals(result, db, {name: spec | {"loss": "v**2"}})
    result["offers"][1]["result"] = {"id": name}
    with pytest.raises(ValueError, match="Different prediction"):
        open_trial.proposals(result, db, {})
