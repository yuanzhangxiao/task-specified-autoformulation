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


def test_different_measured_start_can_drive_a_state_or_an_initial_map():
    c, spec, train = _case()
    c.update(targets=["w", "y"], initialization_mode="shared_causal_initialization")
    spec["graph"]["variable_types"]["w"] = "differential"
    spec["graph"]["initializers"]["w"] = {"mode": "observed_initial", "channel": "w"}
    spec["graph"]["sources"]["w"] = ["w"]
    spec["formula"]["equations"]["w"] = "-w"
    for i, r in enumerate(train):
        r["targets"]["w"] = [i, 0.0, 0.0, 0.0]
        r["targets"]["y"][1] += i
    graph = Graph.from_spec(spec)
    constraints = pool.compile_cuts(c, train)
    assert not constraints.admissible(graph)
    edits, steps = pool._options(graph, train, c)
    idx = [
        i
        for i, step in enumerate(steps)
        if step["driver"] == "w" and step["target"] == "y"
    ]
    assert [steps[i]["form"] for i in idx] == ["direct", "initial"]
    assert all(constraints.admissible(graph | edits[i].graph) for i in idx)
    child = pool._initial_memory(spec, steps[idx[1]], set(train[0]["inputs"]), train)
    assert constraints.admissible(Graph.from_spec(child))
    c["initialization_mode"] = "common_hidden_preparation"
    assert all(step["form"] != "initial" for step in pool._options(graph, train, c)[1])
