"""Coverage, interactive examples and control join checks."""

from copy import deepcopy

import pytest

from scripts.protected_rehearsal import ledger, portal, referrals, tables
from tests.test_protected_rehearsal_review import export


def test_label_audit_distinguishes_changed_checkpoints_from_winner():
    ok = dict.fromkeys(
        ["chosen", "grid", "focus", "outcome", "slots", "applicable"], True
    )
    x = ledger.names_review(
        {
            "x": ok | {"slots_tested": 4},
            "y": ok | {"slots_tested": 4, "slots": False},
            "z": {"applicable": False},
        }
    )
    assert x["joint"] == 1 and x["variants"] == 3 and x["assessed"] == 2
    assert x["matches"]["chosen"] == 2 and x["matches"]["slots"] == 1
    assert x["slots"] == 8 and set(x["different"]) == {"y", "z"}


def test_graph_repair_can_be_reviewed_point_by_point(tmp_path, monkeypatch):
    t, s, q = export(tmp_path, monkeypatch)
    p, fs = tables.build(tmp_path / "r", t, q, s)
    (name,) = t
    row = t[name]
    result = referrals.summarize(t)
    assert result["categories"] == {"repaired": 1}
    assert result["checks"] >= result["both_grids"] >= result["accepted"] > 0
    old = deepcopy(row)
    old["reports"]["final"] = row["reports"]["simple"]
    with pytest.raises(ValueError, match="Disagreement"):
        referrals.reason(old)
    for slot in old["slots"]:
        if slot["tag"].startswith(("focused", "route")):
            for check in slot["audits"]:
                check["violations"].append("feature/0/0/end")
    gate = referrals.reason(old)
    assert gate["category"] == "other_checks" and "feature" in gate["other_checks"]
    old["slots"] = []
    assert referrals.reason(old)["category"] == "no_verified_trial"
    ctrl = {
        "report": row["reports"]["final"],
        "rule": row["models"]["final"],
        "equations": row["detail"]["equations"]["final"],
    }
    other = portal._alternative(tmp_path, {}, row, ctrl)
    args = [row, name, "v00", s["choices"][name], {}, p[name], fs, ctrl, other]
    c = portal.present(*args)
    q = c["responses"][c["referral"]]
    assert q["forecasts"]["control"]["adequate"]
    assert q["forecasts"]["final"]["adequate"]
    assert not q["forecasts"]["simple"]["adequate"]
    assert c["events"][0]["forecast"]["control"] == "final"
    assert any(x.get("pair") == c["referral"] for x in portal.examples([c]))
    bad = deepcopy(ctrl)
    bad["report"]["contrasts"]["pairs"][0]["target"] = "wrong"
    with pytest.raises(ValueError, match="differs"):
        portal._compare(p[name], bad, None)
