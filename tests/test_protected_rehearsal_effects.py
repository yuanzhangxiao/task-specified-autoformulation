"""Hold auxiliary histories fixed after selection. Mixed schedules are queries only."""

from copy import deepcopy

import pytest

from scripts.protected_rehearsal import effects
from tests.test_coupled_revision_channel import design


def bundle():
    off, on, pair = design()
    data = []
    for k, r, level in (("a", off, 3), ("b", on, 16)):
        y = {"q": [1.0, level]}
        data.append(
            r | {"id": k, "observed": y, "forecast": dict.fromkeys(effects.COMPARE, y)}
        )
    case = {
        "status": "assessed",
        "events": data,
        "scales": {"q": 4},
        "reports": {
            k: {"contrasts": {"pairs": [deepcopy(pair)]}} for k in effects.COMPARE
        },
        "models": {k: {"route": None} for k in effects.COMPARE},
    }
    return {"dependencies": {"q": ["w", "u"]}}, {}, case


def test_batch_attribution_no_model_selection(monkeypatch):
    record, proof, case = bundle()
    original = deepcopy(case)

    def project(*args):
        a, b = args[-1]
        assert all("observed" not in q and "targets" not in q for q in (a, b))
        assert a["inputs"]["u"][-1] == 3
        return [({"q": [1, v]}, None) for v in (7, 6)]

    monkeypatch.setattr(effects, "_mixed", project)
    results = effects.evaluate(record, proof, case)
    assert case == original and results["queries"] == 2
    for k in effects.COMPARE:
        y = results["pairs"][0][k]
        assert y["path"] == ["u", "q"]
        assert y["driver_at_on"] == 10 and y["driver_at_off"] == 4
    case["reports"]["final"]["contrasts"]["pairs"][0]["observed"] = 15
    with pytest.raises(ValueError):
        effects.evaluate(record, proof, case)


def test_bad_crossed_schedule_neither_zero_nor_omitted(monkeypatch):
    def fail(*args):
        raise ArithmeticError("bad grid")

    monkeypatch.setattr(effects.predict, "bind", fail)
    value = effects.evaluate(*bundle())
    assert value["pairs"][0]["final"]["unresolved"] == ["bad grid"] * 2
    assert "driver_at_off" not in value["pairs"][0]["final"]
    assert effects.evaluate({}, {}, {"status": "unchanged"})["queries"] == 0
