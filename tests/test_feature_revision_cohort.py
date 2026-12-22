"""The public content, candidate charges and allowed structural change stay bound."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.feature_revision import cohort, experiment, fit, select
from scripts.graph_release import release
from scripts.protected_rehearsal import search
from tests.test_phase_c_run_cohort import packet
from tests.test_protected_rehearsal_nominate import example


def test_check_earlier_packet_even_after_resume(tmp_path):
    public = tmp_path / "inputs"
    public.mkdir()
    d = packet(public / "anything")
    raw = list(release.packet(d))
    refs = {d.name: {"public": content_hash(raw), "count": len(raw[1])}}
    cohort.validate_packets(public, refs)
    with pytest.raises(ValueError, match="roster"):
        cohort.validate_packets(public, {})
    refs[d.name]["public"] = "stale"
    with pytest.raises(ValueError, match="Training inputs differ"):
        cohort.validate_packets(public, refs)


def test_policy_audit_cross_checks_work_and_new_fitted_parameter(tmp_path):
    study, grid, proof, base, _ = example("direct")
    check, coarse = fit.replay(study, base["model"], grid)
    seed = base | {"route": None, "target": None}
    refs = [check["report"]]
    screen, slots, decisions = experiment.evaluate(
        search.Search(study, tmp_path, "key", grid),
        proof,
        seed,
        refs,
        coarse,
        list(select.POLICIES),
        True,
    )
    # This synthetic system has no separate portable public packet.
    selected = {
        choice["rule"]["choice"]: experiment._inspect(
            study, proof, choice, refs, coarse, grid, screen, True
        )
        for item in decisions.values()
        if (choice := item["selected"]) is not None
    }
    assert selected
    decision = {"choices": selected, "attempts": sorted(slots), "decisions": decisions}
    rest = (screen, slots, {"report": refs[0], "rule": seed}, True, False)
    cohort.replay(decision, *rest)
    altered = deepcopy(decision)
    altered["decisions"]["partial"]["work"]["calls"] += 1
    with pytest.raises(ValueError, match="policy"):
        cohort.replay(altered, *rest)
    q = deepcopy(next(iter(selected.values()))["rule"])
    q["model"]["point"].append(0)
    with pytest.raises(ValueError, match="structural budget"):
        cohort._check_cost(seed, q, "route")
