"""Forecast integrity across ordinary and explicit observation equations."""

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import serve
from tests.test_joint_construction_deploy import fake


def example(fallback=False):
    b, p, _ = fake()
    q = p["batch"][0]["schedule"]
    item = {
        "choices": {
            "group1": {"key": "x", "supported": False},
            "group2": {"key": "x", "supported": True},
            "other": {"key": "parent", "supported": True},
        },
        "records": {"x": {"option": {"readout": {}}}},
        "settings": {},
    }
    parent = {
        "design": ids.content_hash(q),
        "fallback": fallback,
        "predicted": {"x": [2.0, 1.0]},
    }
    return b, item, q, parent


@pytest.mark.parametrize(
    ("fallback", "failure"), [(True, True), (False, True), (False, False)]
)
def test_observation_output_has_own_grade_but_never_on_fallback(
    monkeypatch, fallback, failure
):
    b, item, q, parent = example(fallback)
    calls = []

    def test_curve(*a):
        calls.append(a)
        if failure:
            return None, {"issues": ["domain"]}
        return {"x": [2.0, 3.0]}, {"issues": []}

    monkeypatch.setattr(serve.coordinates, "simulate", test_curve)
    answer = serve.answer(b, item, q, parent)["forecasts"]
    assert len(calls) == 1 and set(answer) == set(item["choices"])
    assert not answer["group1"]["supported"]
    main = answer["group2"]
    assert main["supported"] != failure and main["curve"]["fallback"] == failure
    assert (
        main["curve"]["targets"]["x"][1] == (2.0 if fallback else 1.0)
        if failure
        else main["curve"]["targets"]["x"][1] == 3.0
    )
    assert (
        main["served"] == ("persistence" if fallback else "parent")
        if failure
        else main["served"] == "x"
    )


def test_reject_wrong_design_unknown_failure_or_inadmissible_data(monkeypatch):
    b, item, q, par = example()
    with pytest.raises(ValueError, match="parent"):
        serve.answer(b, item, q, par | {"design": "unexpected"})
    for raw in (None, {"x": [2.0, -1.0]}):
        monkeypatch.setattr(
            serve.coordinates, "simulate", lambda *a, y=raw: (y, {"issues": []})
        )
        with pytest.raises(ValueError):
            serve.answer(b, item, q, par)
