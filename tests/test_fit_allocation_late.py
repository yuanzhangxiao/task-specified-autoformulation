"""A final-round nomination can only change the final two candidates."""

from copy import deepcopy

import pytest

from scripts.fit_allocation import late, profiles
from scripts.transfer_hybrid import fit
from tests.test_fit_allocation_contest import scenario


def test_late_block_and_tie():
    data, opts, ref, _ = scenario()
    anchor = ref["D"]
    out = late.fit_all(data, opts, anchor)
    assert len({k["trials"] for k in out["prefix"].values()}) == 1
    for key, item in out["complete"].items():
        assert item["ledger"]["order"][:18] == list(range(1, 19))
        if key != "D":
            assert item["guided"] == 6 and item["sponsored"] <= 2
            assert item["new_fits"] <= 2
    no = late.fit_all(data, dict.fromkeys(opts, fit.EMPTY), anchor)
    assert len({v["equation"] for v in no["complete"].values()}) == 1
    invalid = deepcopy(anchor)
    invalid["fits"][21]["calls"] += 1
    with pytest.raises(ValueError, match="fit"):
        late.fit_all(data, opts, invalid)


def test_no_other_guided_fits_observed():
    data, opts, _, _ = scenario()
    engine = fit.Engine(data)
    s = late.operate(profiles.Live(engine, opts["LF617"]), True)
    assert len(engine.solved) == len(s.paid) == len(s.log) == 24
    assert all(v.offer.key[0] == s.log[18].offer.key[0] for v in s.log[18:])
    assert sum(v.evaluations for v in engine.solved.values()) == s.calls


def test_paired_late_unit():
    from scripts.fit_allocation import late_scores

    def pack(k, j, u, x):
        fields = {
            "trials": 500,
            "changed": False,
            "selected_nomination": False,
            "sponsored": 1,
            "new_fits": 0,
            "minimum": 0.1,
            "issues": 0,
        }
        return {
            "system": k,
            "output": j,
            "group": "trial",
            "seed": u,
            "actual_cap": 480,
            "D": fields | {"error": 0.5, "matched": 0.45},
            "L": fields | {"error": x, "matched": 0.42, "s18": 0.2, "learned": 0.3},
            "LF": fields | {"error": x, "matched": 0.41, "s18": 0.2, "learned": 0.3},
        }

    items = [pack("A", i, seed, 0.2) for i in range(3) for seed in (617, 829)]
    items.extend([pack("B", 0, 617, 0.8), pack("B", 0, 829, 0.6)])
    result = late_scores.aggregate(items, False)
    assert result["LF"]["error"] == pytest.approx(0.45)
    assert result["LF"]["against"]["D"]["mean"] == pytest.approx(-0.05)
    assert result["LF"]["matched_D"]["mean"] == pytest.approx(-0.04)
    with pytest.raises(ValueError):
        late_scores.aggregate([*items, items[0]])
