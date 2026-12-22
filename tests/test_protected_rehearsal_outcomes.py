"""Guard against mismatched optimizer opportunities and intervention comparisons."""

from copy import deepcopy

import pytest

from scripts.protected_rehearsal import outcomes, portal, run, tables, tally
from tests.test_protected_rehearsal_review import export


def test_presentations_compare_identical_numerical_groups_only():
    def row(group, before, final):
        return {
            "group": group,
            "reports": {"parent": {"nmse": before}},
            "issued": {"nmse": final},
            "original_graph": {"reading": "from_text", "required": []},
        }

    table = {
        "one": row("same", 0.2, 0.1),
        "two": row("same", 0.4, 0.11),
        "three": row("different", 0.3, 0.05),
    }
    origins = {k: {"engine": k, "method": "main"} for k in table}
    r = outcomes.presentations(table, origins)
    assert len(r["pairs"]) == 1
    assert r["already_different"] == r["material"] == r["other_engine"] == 1
    assert not r["pairs"][0]["different_method"]
    with pytest.raises(ValueError, match="Incomplete"):
        outcomes.presentations(table, {})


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
    display, paired, requests = portal.supplement(
        tmp_path, {}, screen, roster, alt, "continued"
    )
    assert requests == 0
    assert display["models"]["continued"] == display["models"]["aligned"]
    assert paired[0]["effects"]["continued"] == paired[0]["effects"]["aligned"]
    with pytest.raises(ValueError, match="overwrite"):
        portal.supplement(tmp_path, {}, screen, roster, alt, "final")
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


def test_rare_pair_is_only_complete_when_all_outputs_pass():
    one = {
        "driver": "p",
        "on": "a",
        "off": "b",
        "target": "y",
        "mandatory": True,
        "adequate": True,
    }
    other = one | {"mandatory": False, "target": "x", "adequate": False}

    def measure(*pairs):
        return tally.rare_targets([{"contrasts": {"pairs": list(pairs)}}])

    assert measure(one, other, other | {"driver": "r"}) == {
        "groups": 1,
        "outputs": 2,
        "adequate": 1,
        "complete": 0,
    }
    assert measure(one, other | {"adequate": True})["complete"] == 1
    with pytest.raises(ValueError, match="Repeated output"):
        measure(one, one)


def test_continuations_must_reuse_upstream_search(tmp_path, monkeypatch):
    table, summary, _ = export(tmp_path, monkeypatch)
    record = outcomes.continued(table, {})
    assert record["scores"] == summary["stages"]["final"]
    (k,) = table
    with pytest.raises(ValueError, match="Unpaired"):
        outcomes.continued(table, {"different": {}})
    bad = {"start_rule": table[k]["models"]["simple"]}
    with pytest.raises(ValueError, match="unchanged"):
        outcomes.continued(table, {k: bad})
    bad = {"start_rule": None, "effort": {"refit": {}}}
    with pytest.raises(ValueError, match="Different search"):
        outcomes.continued(table, {k: bad})
