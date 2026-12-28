"""A transferable, sealed sequence with no domain names or research archive."""

import json

import numpy as np
import pytest

from scripts.physical_evidence import example, sequence


def _question():
    q = example.inputs()
    x = np.array(q["proposed"]["positions"])
    q["additional_groups"] = [
        [{"label": "approximation", "positions": (x + 0.02 * np.sin(8 * x)).tolist()}],
        [{"label": "copy", "positions": (3 - x).tolist()}],
    ]
    return q


def test_sensor_budget_and_exclusions_are_fixed_before_reading(tmp_path):
    q = _question()
    location, root = tmp_path / "q.json", tmp_path / "chain"
    location.write_text(json.dumps(q))
    plan = sequence.run(location, root)
    assert plan["status"] == "planned"
    assert sequence.run(location, root, verify=True) == plan
    budget = json.loads((root / "plan.json").read_text())
    assert budget["pilot_size"] == 12 and budget["committed_readings"] == 48
    assert budget["levels"][-1]["blocked"] == "unseparated_spaces:copy"
    assert budget["levels"][-2]["integer_bracket"]["margin"] < 0
    assert budget["levels"][-2]["mean"]["nearest_rival"] == "approximation"
    assert {v["repeats"] for v in budget["levels"][0]["budgets"]} == {1, 2, 4}
    pin = plan["plan"]
    path = tmp_path / "observations.json"
    with pytest.raises(ValueError, match="external pin"):
        sequence.run(location, root, measurement=path, pin="1" * 64)
    z = np.array(q["proposed"]["positions"])[:, 0]
    y = 3 - 2 * z + np.random.default_rng(4).normal(0, 0.1, (2, len(z)))
    measured = {
        "sensor": q["sensor"],
        "positions": q["positions"],
        "plan_sha256": pin,
        "readings": y.tolist(),
    }
    path.write_text(json.dumps(measured))
    opts = {"question": location, "dest": root, "measurement": path, "pin": pin}
    receipt = sequence.run(**opts)
    assert receipt["endorsed_exclusions"] == ["constant", "proxy"]
    assert receipt["causal_role"] == "not_assessed"
    assert receipt == sequence.run(**opts, verify=True)
    levels = json.loads((root / "assessment.json").read_text())["levels"]
    assert [v["status"] for v in levels] == ["endorsed", "endorsed", "unresolved"]
    assert levels[0]["open_tests"] == []
    assert levels[0]["posterior_passed"]
    assert levels[-1]["open_tests"] == ["approximation"]
    assert levels[-1]["joint_p"] == max(levels[-1]["p_values"])
    for change in (
        {"sensor": "other"},
        {"positions": q["positions"][::-1]},
        {"plan_sha256": "2" * 64},
        {"readings": y[:1].tolist()},
        {"readings": [y[0].tolist()] * 2},
        {"readings": (y + 0.1).tolist()},
    ):
        path.write_text(json.dumps(measured | change))
        with pytest.raises(ValueError):
            sequence.run(**opts)
    path.write_text(json.dumps(measured))
    location.write_text(
        json.dumps(q | {"additional_groups": q["additional_groups"][::-1]})
    )
    with pytest.raises(ValueError):
        sequence.run(**opts)


def test_missing_links_withhold_and_aliases_block_only_stronger_questions():
    q = _question()
    for status in ("unsupported", "unlinked", "ambiguous"):
        plan = sequence.plan(sequence.Question.model_validate(q | {"link": status}))
        assert plan["status"] == "withheld" and plan["reason"] == status
    q["rivals"] = [dict(q["proposed"], label="identical")]
    plan = sequence.plan(sequence.Question.model_validate(q))
    assert plan["status"] == "planned"
    assert len(plan["levels"]) == 2
    assert plan["levels"][0]["integer_bracket"]["first_sufficient"]
    assert plan["levels"][1]["blocked"] == "unseparated_spaces:identical"
    assert (
        sequence.plan(
            sequence.Question.model_validate(q | {"pilot_readings": [3.0] * 12})
        )["status"]
        == "withheld"
    )


@pytest.mark.parametrize("problem", ["short", "duplicate", "empty", "extra_field"])
def test_malformed_additions_are_not_dropped(problem):
    q = _question()
    alt = q["additional_groups"][0][0]
    if problem == "short":
        alt["positions"].pop()
    elif problem == "duplicate":
        alt["label"] = q["proposed"]["label"]
    elif problem == "empty":
        q["additional_groups"][0] = []
    else:
        alt["result"] = "ok"
    with pytest.raises(ValueError):
        sequence.plan(sequence.Question.model_validate(q))
