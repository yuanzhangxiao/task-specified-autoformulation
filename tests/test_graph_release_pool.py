"""Protected fitting receives only sealed-capable unfitted proposals."""

from copy import deepcopy

import pytest

from autoformalism.research import transfer_panel
from scripts.graph_release import locks, pool
from scripts.graph_release.topology import Graph
from tests.test_candidate_fitting import _case
from tests.test_joint_construction import _plan


def test_missing_intervention_can_be_repaired_without_being_in_public_graph():
    c, spec, train = _case()
    c["required_inputs"] = []
    spec["graph"]["sources"]["y"].remove("u")
    spec["formula"]["equations"]["y"] = "a*d+c*v"
    del spec["formula"]["parameters"]["b"]
    frozen = deepcopy(spec)
    constraints = pool.compile_cuts(c, train)
    assert not constraints.admissible(Graph.from_spec(spec))
    edits, receipt = pool._extend(spec, c, train, constraints)
    assert edits and receipt["solutions"][0]["cost"] == 1
    assert all(constraints.admissible(Graph.from_spec(s)) for s in edits)
    assert spec == frozen
    banned = pool.compile_cuts(c | {"forbidden_inputs": ["u"]}, train)
    assert not pool._extend(spec, c, train, banned)[0]


def test_integrated_generator_does_not_mutate_public_contract_or_events():
    c, train = transfer_panel.train_case("linear")
    plan = _plan(c, train)
    original = deepcopy((plan, train))
    batch = pool.generate(plan, train, 2)
    assert (plan, train) == original
    assert batch["graph_screen"]["witnesses"]
    assert len(batch["candidates"]) == len(batch["provenance"]) == 2
    assert pool.constructor_id() == pool.constructor_id()


def test_resume_identity_cannot_be_reused_across_different_policies(tmp_path):
    first = locks.pin(tmp_path, {"a": 0}, locks.revision("topology"))

    def fail():
        pytest.fail("unexpected work")

    assert locks.stage(tmp_path, "job", first, lambda: {"x": (1, 2)}) == {"x": [1, 2]}
    assert locks.stage(tmp_path, "job", first, fail) == {"x": [1, 2]}
    with pytest.raises(ValueError, match="frozen artifact"):
        locks.pin(tmp_path, {"a": 1}, locks.revision("topology"))
    with pytest.raises(ValueError, match="plan differs"):
        locks.stage(tmp_path, "job", "different", fail)
