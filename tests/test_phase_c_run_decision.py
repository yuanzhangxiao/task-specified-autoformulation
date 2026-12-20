"""Decision changes occur before any requests and are bound to exact fits."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from scripts.phase_c_run import cohort, decision
from tests.test_phase_c_run_cohort import packet


def test_compatible_chains_only():
    base = ["original", "persistence"]

    def record(n, yes=True):
        return {"name": n, "review": {"accept": yes}}

    assert decision.order(base, record("compact"), "trial", None) == [
        "protected_gain",
        "compact",
        *base,
    ]
    assert decision.order(base, record("compact", False), None, None) == base
    assert decision.order(base, record("cycle"), None, "broad") == [
        "expanded_feedback",
        "cycle",
        *base,
    ]
    assert decision.order(base, record("cycle"), None, "parent") == ["cycle", *base]
    for err in [
        (record("cycle"), "gain", None),
        (record("compact"), None, "broad"),
        (record("original"), None, None),
    ]:
        with pytest.raises(ValueError):
            decision.order(base, *err)


def fit_public(tmp_path: Path):
    a = packet(tmp_path / "public")
    spec = cohort.manifest(tmp_path / "cohort", [a])["public"]
    path = cohort.fitting(tmp_path / "cohort", spec)
    receipt = cohort._one(path, *cohort.release.packet(a), spec["public"])
    return a, path, receipt


def test_combined_export_and_wrong_parent(tmp_path):
    _, path, receipt = fit_public(tmp_path)
    dest = tmp_path / "selected"
    selected = decision.finalize(dest, path, receipt)
    assert selected == decision.finalize(dest, path, receipt)
    assert selected["order"][0] == "balance"
    reloaded, records = decision.load(dest, selected["artifact_sha256"])
    assert reloaded == selected
    assert (
        selected["reviews"]["balance"]["model"] == records["balance"]["artifact_sha256"]
    )
    with pytest.raises(ValueError):
        decision.finalize(dest, path, receipt | {"gains": "later"})
    with pytest.raises(ValueError):
        decision.load(dest, "wrong")
    file = dest / "models" / "balance.json"
    changed = deepcopy(records["balance"])
    changed["method"] = "response_reference"
    file.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        decision.load(dest)
