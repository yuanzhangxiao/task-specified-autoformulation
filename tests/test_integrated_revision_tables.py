"""The evidence export never suppresses small losses or treats abstention as a fit."""

from collections import defaultdict

import pytest

from scripts.discovery_llm import protocol as p
from scripts.information_revision import experiment, panels, recount, tables
from tests.test_integrated_revision_recount import synthetic


def _missing():
    return {
        "loss": None,
        "identity": None,
        "support": False,
        "primary": "none",
        "factor": 1,
        "scope": {"decision": "absent"},
        "conditional": {"status": "outside_ode_scope"},
        "declared": None,
        "dormant": None,
        "silent": [],
        "origin": None,
        "chosen": None,
        "variables": 0,
        "all_energy": None,
        "contrast": None,
        "work": {"slots": 0, "calls": 0},
        "slots": [],
    }


def test_ledger_complete_and_detects_tampering(tmp_path):
    job = synthetic(tmp_path / "example", tmp_path / "raw")
    metrics, diagnostics, out = (tmp_path / k for k in ("score", "reports", "tables"))
    score_tag = recount.run(**job, dest=metrics)
    pin = p.save(diagnostics / "registration.json", {"training": job["training"]})
    jobs = {}
    for k in ("box/s0", "renamed/s0"):
        jobs[k] = p.save(
            diagnostics / "cases" / (k + ".json"),
            {
                "job": k,
                "analysis": pin,
                "arms": {k: _missing() for k in experiment.ALL},
                "early": {},
            },
        )
    tag = p.save(diagnostics / "summary.json", {"jobs": jobs, "analysis": pin})

    def run(verify):
        return tables.run(diagnostics, tag, metrics, score_tag, out, verify=verify)

    report = run(False)
    assert report == run(True)
    val = p.load(out / "review.json", report)
    assert val["files"]["events"]["rows"] == 72
    assert "increases" not in val["files"]
    assert val["groups"]["fresh"]["joint-reference"]["same_curve"] == 8
    (out / "events.csv").write_bytes(b"")
    with pytest.raises(ValueError, match="table"):
        run(True)


def test_no_credit_or_unlisted_harm():
    x = _missing()
    assert panels.columns(x)["silent_pairs"] is None
    with pytest.raises(ValueError, match="Support"):
        panels.columns(x | {"support": True})
    record = {
        "nmse": 1.0,
        "served": "s",
        "supported": True,
        "route": "primary",
        "curve": "A",
    }
    worse = record | {"nmse": 1.0 + 1e-13, "curve": "B", "supported": False}
    row = panels.differences(worse, record)
    assert row["strict_increase"] and row["change"] == "tie" and row["lost_support"]
    assert not row["same_curve"] and not row["material"]
    assert tables._value("=1+1") == "'=1+1"
    base = {
        "job": "z/s7",
        "system": "z",
        "group": "others",
        "prior_library_failure": True,
        "contrast": "a-b",
    }
    with pytest.raises(ValueError, match="Unpaired"):
        panels.group_summaries([base | row], [base | row])


def test_history_must_be_unchanged():
    x = _missing()
    with pytest.raises(ValueError, match="historical"):
        panels.record(
            defaultdict(list),
            "z/s4",
            "fam",
            {"arms": {"reference": x}},
            {},
            {"last": "other", "unchanged": True},
        )
