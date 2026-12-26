"""Keep controls, revisions, scientific decisions and forecasts separable."""

from dataclasses import asdict

import pytest

from scripts.feedback_paths.integrate import Data
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_selection.policy import Candidate
from scripts.process_evidence import interpret, optimize, selection, study
from tests.test_feedback_paths_fit import oscillator
from tests.test_process_evidence_interpret import B, claim, prior, record


def assessment(name, loss, supported, strict=False):
    out = {}
    for scope, ok in (("process", supported), ("strict", strict)):
        finding = {
            "kind": "opposition",
            "source": "u1",
            "target": "y1",
            "status": "consistent" if ok else "unresolved",
            "veto": False,
        }
        out[scope] = Candidate(name, loss, (2,), name, (finding,), ())
    return out


def slots():
    return {
        arm + "-00-0" + suffix: {
            "option": {
                "arm": arm + suffix,
                "start": 0,
                "initial": [1],
                "focus": bool(suffix),
                "readout" if arm == "extend" else "model": {},
            }
        }
        for arm in ("refit", "extend")
        for suffix in ("", "-c")
    }


def test_no_crossing_of_controls_or_reads_and_separate_science():
    x = selection.partition(slots(), True)
    assert not x["flows"]
    assert x["strict"] == x["combined"] == ["extend-00-0", "extend-00-0-c"]
    p = {
        "a": assessment("a", 0.1, False),
        "extend-00-0": assessment("extend-00-0", 0.2, True),
        "extend-00-0-c": assessment("extend-00-0-c", 0.101, True),
        "refit-00-0": assessment("refit-00-0", 0.03, True, True),
    }
    d = selection.decisions({"a"}, p, x, True)
    assert d["recheck"]["primary"]["key"] == "a"
    assert d["refit_c"]["primary"]["key"] == "a"  # failed start
    assert d["control"]["primary"]["key"] == "refit-00-0"
    assert d["extend"]["primary"]["key"] == "a"
    assert d["extend"]["scientific"]["key"] == "extend-00-0"
    assert d["combined"]["primary"]["key"] == "extend-00-0-c"
    assert d["combined"]["same_equation"]["process"]["supported"]
    assert not d["combined"]["same_equation"]["strict"]["supported"]
    assert d["strict"]["primary"]["key"] == "a"
    assert d["flows"]["scientific"] is None
    d = selection.decisions({"a"}, p, x, False)
    assert (
        not d["control"]["primary"]["supported"] and d["combined"]["scientific"] is None
    )
    with pytest.raises(ValueError, match="retained"):
        selection.decisions({"missing"}, p, x, False)


def test_match_failed_attempts_before_filtering():
    run = slots()
    run["refit-00-0-c"]["option"]["initial"] = [2]
    with pytest.raises(ValueError, match="starting point"):
        selection.partition(run, True)
    del run["refit-00-0-c"]
    with pytest.raises(ValueError, match="Unpaired"):
        selection.partition(run, True)
    del run["extend-00-0-c"]
    x = selection.partition(run, False)
    assert x["refit"] == x["refit_c"]
    assert x["extend"] == x["extend_c"]
    del run["extend-00-0"]
    with pytest.raises(ValueError, match="budgets"):
        selection.partition(run, False)


def test_actual_small_reinterpretation_can_change_support_without_changing_fit():
    rows, m = oscillator()
    data = Data.prepare(B, rows)
    old = prior(claim("hidden_relay"))
    bound = interpret.bind(
        B, old, record(claim("opposition"), claim("driver_unspecified_opposition"))
    )
    r = optimize.attempt(B, data, {"model": asdict(m), "start": 1}, [], budget=52)
    chosen = {
        "key": "a",
        "loss": r["result"]["loss"],
        "grade": "conflicting",
        "supported": False,
    }
    earlier = {
        "groups": {
            "HJ+": {
                "primary": chosen,
                "reference": chosen,
                "scientific": None,
                "qualified": ["a"],
            }
        },
        "key": "a",
        "packet": "p",
        "parent": {},
        "public": {},
        "settings": data.info,
        ids.DIGEST: "previous",
    }
    case = study.Case("a", B, data, rows, earlier, {"a": r}, bound, "binding")
    result = selection.assess(
        case, {"options": {}, "contrasts": [], ids.DIGEST: "old"}, {}, "tag"
    )
    item = result["choices"]
    assert item["legacy/primary"] == item["strict/primary"]
    primary = item[selection.PRIMARY]
    assert (
        primary["key"] == "a"
        and primary["supported"]
        and primary["loss"] == chosen["loss"]
    )
