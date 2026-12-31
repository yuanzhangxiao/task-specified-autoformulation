"""Preserve the exact study roster and strict single-branch isolation."""

from types import SimpleNamespace

import pytest

from scripts.robust_transfer import backup, solver, study
from tests.test_protected_functions_routes import matched_problem


def test_registry_and_missing_or_repeated_record():
    methods = study.registered()
    assert len(methods) == len(set(methods)) == 50
    assert study.version()["plan"] == study.PIN
    job = SimpleNamespace(name="packet/s1", rep=1)
    old = {"jobs": {job.name: {"models": {"frozen.s1": "prior"}}}}
    new = {
        k: {f"{a}.s1": "tag" for a in backup.ARMS}
        for k in ("primary", "replacements", "models")
    }
    result = study.joined({job.name: new}, old, [job])
    assert result[job.name]["models"]["frozen.s1"] == "prior"
    with pytest.raises(ValueError, match="matched jobs"):
        study.joined({}, old, [job])
    with pytest.raises(ValueError, match="treatment"):
        study.joined({job.name: new | {"primary": {}}}, old, [job])


def test_matched_and_standalone_keep_same_selected_forecasts(tmp_path):
    problem, _, parent = matched_problem()
    pool = {"trials": {}}
    data, routes = study.compare(
        solver.Search(problem, tmp_path, "a", False), pool, parent, []
    )
    compact, one = study.compare(
        solver.Search(problem, tmp_path, "a", True), pool, parent, [], single=True
    )
    assert one == {"combined": routes["combined"]}
    assert data["decisions"]["combined"] == compact["decisions"]["combined"]
    assert (
        data["decisions"]["combined"]["primary"]
        == data["decisions"]["compact"]["primary"]
    )
    assert data["decisions"]["shield"]["primary"] == data["parent"]
    assert data["decisions"]["backup"]["replacements"] == []
    assert routes["compact"]["alternatives"] == []
    assert compact["panel"]["physical"]["starts"] <= 3
    assert data["numeric"] == compact["numeric"]


def test_no_initial_candidate_has_no_scientific_endorsement(tmp_path):
    problem, *_ = matched_problem()
    result, routes = study.compare(
        solver.Search(problem, tmp_path, "empty", False), {"trials": {}}, None, []
    )
    assert result["panel"]["status"] == "absent"
    assert not any(v["supported"] for v in routes.values())
    assert {v["primary"] for v in routes.values()} == {"none"}
