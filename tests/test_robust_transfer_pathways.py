"""A declared path can pass while training demands another one."""

from copy import deepcopy
from pathlib import Path

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.model_discovery import inputs
from scripts.robust_transfer import pathways, preflight, profiles, single
from tests.test_model_discovery_inputs import fresh
from tests.test_protected_functions_routes import matched_problem


def test_obligation_and_unrepresented_trajectory_are_separate():
    problem, _, parent = matched_problem()
    row = profiles.describe(problem.data, parent) | {"supported": True}
    check = pathways.assess(row)
    assert check["formal_support"]
    assert check["status"] == "material_input_conflict"
    (one,) = check["examples"]
    assert one["input"] == "load" and one["target"] == "position"
    assert one["gap"] > 0 and one["material"]
    assert one["floor"] == check["floor"]
    duplicate = deepcopy(row)
    h = duplicate["history"]
    h["roles"]["u3"] = "spare"
    h["conditional"].append(h["conditional"][0] | {"source": "u3"})
    other = pathways.assess(duplicate)
    assert len(other["examples"]) == 2 and other["floor"] == check["floor"]
    assert not pathways.assess(row | {"supported": False})["formal_support"]
    with pytest.raises(ValueError, match="floor"):
        pathways.assess(row | {"training_nmse": 0.0})


def test_no_isolating_witness_is_never_named_as_the_cause():
    problem, _, parent = matched_problem()
    row = profiles.describe(problem.data, parent) | {"supported": False}
    h = row["history"]
    h["conditional"] = []
    check = pathways.assess(row)
    assert check["status"] == "material_floor_without_single_driver"
    assert not check["examples"]
    for bound, status in [(0, "no_conflict_detected"), (1e-8, "below_or_at_threshold")]:
        h.update(bound=bound, by_target={"y1": bound})
        assert pathways.assess(row)["status"] == status
    with pytest.raises(ValueError, match="formal"):
        pathways.assess(row | {"supported": 1})


def test_panel_seal_replay_and_tampering(tmp_path):
    problem, _, parent = matched_problem()
    row = profiles.describe(problem.data, parent) | {"supported": True}
    root = tmp_path / "trained"
    records = {"demo": {"models": {"one.s0": row}}}
    files = {
        Path(m.__file__).name: ids.sha(Path(m.__file__)) for m in (preflight, profiles)
    }
    pin = ids.write(
        root / "analysis/profiles.json",
        {"systems": records, "runtime": files, "training": "fixed"},
    )[ids.DIGEST]
    dest = tmp_path / "audit"
    result = pathways.run(root, pin, dest)
    assert result["summary"]["one"]["supported"]["material_input_conflict"] == 1
    assert pathways.run(root, pin, dest, verify=True) == result
    assert pathways.run(root, pin, dest) == result
    with pytest.raises(ValueError, match="commitment"):
        pathways.run(root, "a" * 64, dest)
    with pytest.raises(ValueError, match="directory"):
        pathways.run(root, pin, root / "other")
    (dest / "pathways.json").write_text("{}")
    with pytest.raises(ValueError, match="commitment"):
        pathways.run(root, pin, dest)


def test_absent_primary_cannot_acquire_coverage(tmp_path):
    packet, request, root = fresh(tmp_path)
    problem = inputs.load(packet, request)
    config = {"kind": single.KIND, "packet": packet.name, "inputs": problem.identity}
    plan = locks.pin(root, config, single.sources())
    point = {
        "mode": "combined",
        "selected": None,
        "primary": "none",
        "supported": False,
        "specification": config,
        "alternatives": [],
        "plan": plan,
    }
    desc = single.describe(problem.data, point) | {"plan": plan}
    point["description"] = ids.write(root / "description.json", desc)[ids.DIGEST]
    pin = ids.write(root / "result.json", point)[ids.DIGEST]
    result = pathways.run(root, pin, tmp_path / "check", packet=packet)
    assert result["summary"]["status"] == "unassessed"
    assert result["summary"]["floor"] is None
    assert (
        pathways.run(root, pin, tmp_path / "check", packet=packet, verify=True)
        == result
    )
    with pytest.raises(ValueError, match="Incompatible"):
        pathways.primary(tmp_path / "wrong", root, pin)
