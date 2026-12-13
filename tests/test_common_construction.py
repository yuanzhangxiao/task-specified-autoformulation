"""Exercise the shared menu, response gate, and resumable training policy."""

import numpy as np
import pytest
from scipy.signal import lsim

from autoformalism.research import common_admission as gates
from autoformalism.research import common_construction as search
from autoformalism.research import common_prompt, discovery_scalar
from autoformalism.research import trajectory_function_fitting as solver
from scripts import run_automatic_construction as base
from scripts import run_common_construction as runner


def test_single_state_takes_two_independent_signals_with_one_decay():
    rows = []
    time = np.linspace(0, 10, 101)
    for i in (1, 2, 3):
        x = np.sin(time * i)
        u = np.cos(0.5 * i * time) - 1
        _, y, _ = lsim(
            (
                np.array([[-1, 1], [0, -0.1]]),
                np.array([[0, 0], [3, -2]]),
                np.array([[1, 0]]),
                np.zeros((1, 2)),
            ),
            np.column_stack([x, u]),
            time,
            X0=[0, 0.3],
        )
        rows.append(
            {
                "id": f"train_{i}",
                "time": time,
                "supplied": {"a": x, "b": u},
                "targets": {"y": y},
            }
        )
    models = list(discovery_scalar._memory(rows, "y", ["a", "b"], "p", 1, joint=True))
    first = models[0]
    assert first["evidence"]["joint"]
    assert first["graph"]["sources"]["pz0"] == ["a", "b", "pz0"]
    assert len(first["graph"]["initializers"]) == 2
    assert first["evidence"]["screen_nmse"] < 1e-14
    params = first["formula"]["parameters"]
    assert [params[k] for k in ("pg0", "pg1", "pc0")] == pytest.approx([3, -2, 0.3])
    solver.validate_formula(first["graph"], first["formula"])


@pytest.mark.parametrize("task", list(base.TASKS))
def test_identical_operation_registry_with_semantic_prerequisites(task):
    packet = base.PUBLIC / base.TASKS[task]
    rows = base.events(packet, "train")
    contract = common_prompt.interpret(
        (packet / "proposer_prompt.txt").read_text(), rows
    )
    menu = search.opportunities(contract)
    assert set(menu["operations"]) == search.OPERATIONS.keys()
    assert menu["operations"]["joint_filter"] == "available"
    assert (menu["operations"]["transfer"] == "available") == bool(contract["balance"])
    assert all(
        contract["units"][a] == contract["units"][b]
        for a, b in menu["compatible_pairs"]
    )
    with pytest.raises(ValueError, match="train"):
        search.generate(contract, [rows[0] | {"trajectory_id": "val_01"}], 2)
    with pytest.raises(ValueError, match="positive"):
        search.generate(contract, rows, 0)


def test_insensitive_equation_and_rare_contrast_are_distinct():
    graph = {
        "variable_types": {"y": "differential"},
        "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        "sources": {"y": ["u"]},
    }
    spec = {
        "graph": graph,
        "formula": {
            "equations": {"y": "gain*u"},
            "initializers": {},
            "parameters": {"gain": 1.0},
        },
    }
    rows = [
        {
            "time": [0, 1, 2],
            "inputs": {"u": [0, i, 0]},
            "targets": {"y": [0, 0.5 * i, i]},
            "auxiliaries": {},
            "covariates": {},
            "trajectory_id": f"train_{i}",
        }
        for i in (0, 1)
    ]
    contract = {"targets": ["y"], "required_inputs": ["u"]}

    def verdict(gain):
        fit = {
            "parameters": {"gain": gain},
            "scales": {"y": 1.0},
            "effective_sources": graph["sources"],
        }
        curves = [
            {
                "trajectory_id": r["trajectory_id"],
                "time": r["time"],
                "observed": r["targets"],
                "predicted": {"y": [gain * x for x in r["targets"]["y"]]},
            }
            for r in rows
        ]
        return gates.qualify(contract, spec, fit, rows, {"curves": curves})

    assert not verdict(1.0)["reasons"]
    assert verdict(-1.0)["reasons"] == ["u single-event contrast unresolved"]
    assert "u response unresolved" in verdict(1e-12)["reasons"]
    with pytest.raises(ValueError, match="development"):
        gates.replay(spec, {}, rows, "test", contract)


def test_common_search_prohibits_profiles_or_validation_and_resumes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(base, "TASKS", {"opaque_label": base.TASKS["basin"]})
    monkeypatch.setattr(runner, "LIMITS", (1, 2))
    monkeypatch.setitem(base.BUDGET, "max_evaluations", 8)
    monkeypatch.setattr(
        base, "_contract", lambda *args: pytest.fail("reviewed mapping leaked")
    )
    old = base.events

    def events(folder, split):
        assert split == "train"
        return old(folder, split)

    monkeypatch.setattr(base, "events", events)
    with pytest.raises(FileNotFoundError):
        runner.verified(tmp_path)
    before = runner._worker

    def halt(args):
        if args[1].endswith("02"):
            raise RuntimeError("simulated interruption")
        before(args)

    monkeypatch.setattr(runner, "_worker", halt)
    with pytest.raises(RuntimeError, match="interruption"):
        runner.run(tmp_path)
    saved = tmp_path / "fits/opaque_label-01.json"
    first = saved.read_bytes()
    monkeypatch.setattr(runner, "_worker", before)
    result = runner.run(tmp_path)
    assert saved.read_bytes() == first
    plan, records, decision, _ = runner.verified(tmp_path)
    assert len(records) == 2
    assert decision == result == runner.run(tmp_path)
    counts = plan["menus"]["opaque_label"]["counts"]
    assert counts["joint_memory_2"]["no paired balance"] > 0
    assert counts["paired balance"]["selected for fit"] == 2
    assert decision["leaders"]["1"]["opaque_label"] == "opaque_label-01"
    saved.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        runner.verified(tmp_path)


def test_renamed_roles_survive_assembly_and_fitting():
    """Role parsing and structural checks must agree even after renaming."""
    packet = base.PUBLIC / base.TASKS["cstr-hard"]
    rows = base.events(packet, "train")
    prompt = (packet / "proposer_prompt.txt").read_text()
    prompt = prompt.replace("feed", "inlet").replace("jacket", "shell")
    for old, new in {
        "T": "out",
        "Cf": "input1",
        "Tf": "input2",
        "Tjf": "input3",
    }.items():
        prompt = prompt.replace(f"{old}(t)", f"{new}(t)")
        for row in rows:
            for group in ("inputs", "targets"):
                if old in row[group]:
                    row[group][new] = row[group].pop(old)
    contract = common_prompt.interpret(prompt, rows)
    assert contract["public_descriptions"]["input3"] == "shell-inlet temperature input"
    (entry,) = search.generate(contract, rows, 1)["shortlist"]
    assert entry["preflight"]["public"]["thermal_roles"] == {
        "feed temperature": ["input2"],
        "jacket": ["input3"],
        "concentration": ["input1"],
    }
    result = runner._compute(
        entry["spec"], contract, rows, base.BUDGET | {"max_evaluations": 30}
    )
    assert result["choice"] == "parent"
    assert result["audit"]["input_use"]["input3"]["sensitivity"]["passed"]


def test_independent_scoring_waits_for_seal_and_training_export_has_no_validation(
    tmp_path, monkeypatch
):
    from scripts import score_common_construction as score

    monkeypatch.setattr(base, "TASKS", {"basin": base.TASKS["basin"]})
    monkeypatch.setattr(runner, "LIMITS", (1,))
    monkeypatch.setitem(base.BUDGET, "max_evaluations", 8)
    original = base.events
    profile = base._contract
    opened = []

    def logged(packet, split):
        opened.append(split)
        if split == "val":
            assert (tmp_path / "frozen.json").is_file()
            assert (tmp_path / "training_models.json").is_file()
        return original(packet, split)

    def reviewed(*args):
        assert (tmp_path / "frozen.json").is_file()
        opened.append("reviewed")
        return profile(*args)

    monkeypatch.setattr(base, "events", logged)
    monkeypatch.setattr(base, "_contract", reviewed)
    with pytest.raises(FileNotFoundError):
        score.score(tmp_path)
    assert not opened
    runner.run(tmp_path)
    assert opened == ["train"]
    decision = score.score(tmp_path)
    assert opened[-2:] == ["reviewed", "val"]
    assert decision["models"]["basin-01"]["eligible"]
    assert score.score(tmp_path) == decision
    exported = (tmp_path / "training_models.json").read_text()
    assert "val_00" not in exported and "validation_nmse" not in exported
