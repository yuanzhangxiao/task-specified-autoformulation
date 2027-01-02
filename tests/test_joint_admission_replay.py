from copy import deepcopy

import numpy as np
import pytest

from scripts.feedback_paths.integrate import inputs
from scripts.joint_admission import replay
from tests.test_guarded_completion_policy import control


def test_replay_independently_checks_units_and_training():
    p, base = control()
    t = p.data
    q = deepcopy(base["selected"])
    audit = replay._training(t, q)
    assert max(r["max_sd"] for r in audit["independent"]) < 1e-5
    for row, loss in zip(
        audit["independent"], audit["errors"]["per_event"], strict=True
    ):
        reference = np.mean(list(row["nmse"].values()))
        assert abs(np.sqrt(loss) - np.sqrt(reference)) <= row["rms_sd"] + 1e-12
    q["result"]["loss"] += 0.1
    with pytest.raises(ValueError):
        replay._training(t, q)


def test_twice_duration_with_an_authentic_start_and_both_input_roles():
    p, base = control()
    t = p.data
    q = inputs(t.rows[0])
    name = t.brief.keys["y1"]
    start = {"start": q["initial"], "minimum": 1.0}
    src = {
        "checks": [
            {
                "target": "y1",
                "duration": 2 * (q["time"][-1] - q["time"][0]),
                "physical_inputs": dict.fromkeys(q["inputs"] | q["auxiliaries"], 0.0),
                "starts": [start],
            }
        ]
    }
    [(design, target, prior)] = list(replay.witnesses(t, src))
    assert target == name
    assert len(design["time"]) == 2 * len(q["time"]) - 1
    value = replay._witness(t, base, design, target, prior, {})
    assert value["minimum"] >= 0 and not value["substitute"]
    start["start"] = {name: -100.0}
    with pytest.raises(ValueError):
        list(replay.witnesses(t, src))
