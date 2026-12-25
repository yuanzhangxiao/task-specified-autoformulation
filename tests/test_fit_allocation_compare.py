"""Count both seeds once per system and compare the expected single-arm coin loss."""

import pytest

from scripts.fit_allocation import compare as c


def case(name, i, seed, loss):
    record = dict.fromkeys(c.FIELDS, 0)
    record.update(error=loss, minimum=0.1, equation="t")
    slot = record | {
        "prefix": record,
        "audit": {"claims": [], "terms": []},
        "truth": None,
    }
    arm = dict.fromkeys(c.METHODS, slot) | {
        "counterfactual": {"floor": 0.1, "common": 9},
        "sweep": [{"error": loss, "minimum": 0.1, "trials": 2, "sponsored": 1}] * 25,
    }
    return {
        "group": "physical",
        "system": name,
        "output": i,
        "key": name + str(i),
        "seed": seed,
        "arms": {"LF": arm, "L": arm},
        "cost": {
            "states": 20,
            "forms": 1,
            "requests": 2,
            "profiles": 24,
            "trials": 45,
            "cold": 16,
        },
    }


def test_average_sensors_within_device():
    rows = [case("a", i, s, 5 if s == 617 else 3) for i in range(3) for s in c.r.SEEDS]
    rows.extend(case("b", 0, s, 2) for s in c.r.SEEDS)
    info = c.summarize(rows)
    r = info["tables"]["physical"]["LF"]["method"]["learned"]
    assert r["primary"]["error"] == 3
    assert r["primary"]["against_coin"]["mean"] == 0
    assert info["cost"]["profiles"] == 96
    assert r["regret"] == 0.0
    with pytest.raises(ValueError):
        c.summarize(rows[:-1])
    with pytest.raises(ValueError):
        c.summarize(rows[:1])
