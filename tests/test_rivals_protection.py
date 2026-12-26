"""Both sides can retain earlier fits. No observed responses enter this choice."""

import pytest

from scripts.competing_hypotheses import numerics, protection, recheck
from tests.test_rivals_shared import reversal


def test_an_earlier_solution_is_retained_and_can_be_restored_prospectively():
    clean = {"warnings": {}, "omitted_warnings": {}, "error": 1.0}
    unsafe = dict(clean, omitted_warnings={"u": -2.0}, error=0.25)
    assert protection.winner(clean, clean) == {"fit": "old", "screen": "old"}
    assert protection.winner(clean, unsafe) == {"fit": "new", "screen": "old"}
    assert protection.winner(None, unsafe) == {"fit": "new", "screen": "new"}
    assert protection.winner(None, None) == {"fit": None, "screen": None}
    with pytest.raises(ValueError):
        protection.winner(clean, dict(unsafe, warnings={"y": -2.0}))


def test_replay_pools_both_opponents():
    p, rows = reversal(4, "b", "force")
    fold = numerics.split(p.task, rows, 0)
    q, f, _ = recheck.prepare(p, fold, rows[::2])
    result = protection.fit_both(p, fold, q, f)
    saved = protection.score(result, rows)
    assert saved["choices"] == result["choices"]
    for name in ("compliant", "entire"):
        res = result["choices"]["expanded_domain"][name]
        assert set(res["tags"]) == {"old", "new"}
        before, after = (
            saved["fits"][k]["selected"][res["tags"][k]] for k in ("old", res["fit"])
        )
        assert after["error"] <= before["error"]
