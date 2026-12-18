"""The stricter comparison uses training-only anchors and earlier safeguards."""

from copy import deepcopy

import pytest

from scripts import audit_compensation_phases as audit

pytest_plugins = ("tests.test_feedback_limits",)


def _settings(case):
    engine, evidence, curves = case
    initial = engine.spec["formula"]["parameters"]
    pair = evidence["pairs"][0]["pair"]
    trial = initial | {"k_z": -1.5}
    return (
        engine,
        audit.feedback_limits.Limits(*case),
        curves,
        {"fit": {"parameters": initial}},
        trial,
        sorted(initial),
        {"route": {"upstream_gain": "k_z"}},
        pair,
    )


@pytest.mark.parametrize("levels", [True, False])
def test_two_start_window_checks_are_independent_of_target_names(example, levels):
    inputs = _settings(example)
    curves = deepcopy(inputs[2])
    e, limits = inputs[:2]
    fits = [audit._solve(*inputs, levels, start) for start in range(2)]
    assert fits[0]["initial"] != fits[1]["initial"]
    assert curves == inputs[2]
    for outcome in fits:
        assert outcome["success"] and 0 < outcome["calls"] <= 500
        params = outcome["parameters"]
        assert -2.0 <= params["k_z"] <= 0.0
        replay = deepcopy(curves)
        for (values, _), row in zip(
            e.model.run(e.records, e.vector(params)), replay, strict=True
        ):
            row["predicted"] = dict(zip(e.names, values.tolist(), strict=True))
        checked = limits.compare(replay)
        assert not [
            v for v in checked["violations"] if levels or not v.startswith("level/")
        ]
        assert checked["fraction"] <= 1.0 + 1e-5


def test_timeout_and_incomplete_fit_withhold_confirmation(example, monkeypatch):
    inputs = list(_settings(example))
    monkeypatch.setitem(audit.POLICY, "budget", 1)
    assert not audit._solve(*inputs, True, 0)["success"]
    inputs[3] = {"fit": {"parameters": {}}}
    inputs[5] = ["k_z"]
    with pytest.raises(ValueError, match="Unbound"):
        audit._solve(*inputs, True, 0)
