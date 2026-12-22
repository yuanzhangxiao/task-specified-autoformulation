"""Guard against mismatched optimizer opportunities and intervention comparisons."""

from copy import deepcopy

import pytest

from scripts.protected_rehearsal import outcomes, portal, run, tables
from tests.test_protected_rehearsal_review import export


def test_compare_secondary_optimizer_without_replacing_any_primary(
    tmp_path, monkeypatch
):
    table, summary, probes = export(tmp_path, monkeypatch)
    (name,) = table
    case = table[name]
    slots = [s for s in case["slots"] if s["tag"].startswith(("route", "focused"))]
    saved = deepcopy(case)
    alt = {
        "slots": slots,
        "effort": run.budget(slots),
        "original": run.budget(slots),
        "report": case["reports"]["final"],
        "rule": case["models"]["final"],
        "outcome": case["recovery"]["outcome"],
        "metrics": {"agreement_sd": 0.0},
        "equations": case["detail"]["equations"]["final"],
    }
    report = outcomes.paired(table, {name: alt})
    assert report["primary"] == report["aligned"]
    assert report["nominated"] == 1 and not report["changed"]
    assert report["primary"]["categories"] == {"repaired": 1}
    assert report["transitions"]["fixed"]["gained"]
    pairs, _ = tables.build(tmp_path / "out", table, probes, summary)
    screen, roster, queries = portal.supplement(tmp_path, {}, case, pairs[name], alt)
    assert queries == 0
    assert roster[0]["effects"]["aligned"] == roster[0]["effects"]["final"]
    assert roster[0]["forecasts"]["aligned"] == roster[0]["forecasts"]["final"]
    assert (
        screen["events"][0]["forecast"]["aligned"]
        == case["events"][0]["forecast"]["final"]
    )
    assert case == saved and "aligned" not in pairs[name][0]["forecasts"]
    with pytest.raises(ValueError, match="Missing"):
        outcomes.paired(table, {})
    for key, val in (("slots", slots[1:]), ("effort", {}), ("original", {})):
        with pytest.raises(ValueError, match="opportunities"):
            outcomes.paired(table, {name: alt | {key: val}})
    case["reports"]["final"]["contrasts"]["pairs"][0]["driver"] = "another"
    with pytest.raises(ValueError, match="different measured"):
        outcomes.transitions(table)


def test_secondary_inherits_an_unchanged_case_and_registers_no_fits(
    tmp_path, monkeypatch
):
    table, _, _ = export(tmp_path, monkeypatch)
    (name,) = table
    case = table[name]
    label = "no_failed_informative_response"
    case["recovery"] = {"focus": None, "outcome": label}
    res = outcomes.paired(table, {name: {"outcome": label}})
    assert res["primary"] == res["aligned"]
    assert res["nominated"] == 0
    with pytest.raises(ValueError, match="without a nominated"):
        outcomes.paired(table, {name: {"outcome": label, "slots": []}})
