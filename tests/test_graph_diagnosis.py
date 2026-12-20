"""A held event cannot affect the support family or its training decision."""

import json

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_diagnosis import panel


def write(tmp_path):
    root = tmp_path / "packet"
    root.mkdir()
    (root / "proposer_prompt.txt").write_text("""Required mechanisms:
- Input memory, sustained coupling and nonlinear feedback to the output.

Target channels:
- dial(t): observed output
Declared external inputs:
- wire(t): supplied
Supplied auxiliaries:
- none
Use a common hidden start, measured initial target and piecewise-linear inputs.
""")
    t = np.linspace(0, 16, 41)
    rows = [
        {
            "time": t.tolist(),
            "inputs": {"wire": (i * np.sin(t / 5)).tolist()},
            "trajectory_id": f"train_{i:03d}",
            "covariates": {},
            "auxiliaries": {},
            "targets": {"dial": (np.sin(t) + 0.25 * i).tolist()},
        }
        for i in range(8)
    ]
    (root / "train.json").write_text(json.dumps({"name": "train", "rows": rows}))
    return root, rows


def test_replay_commands_and_training_immutability(tmp_path):
    root, rows = write(tmp_path)
    first = panel.assess(tmp_path / "diagnose", root, singles=True)
    assert first == panel.assess(tmp_path / "diagnose", root, singles=True)
    assert len(first["records"]) == 17
    answer = first["records"]["single-7"]["basis"]
    q = panel.check(answer, inputs(rows[-1]))
    assert q["outside"] > 0 and q["lower_nmse"] > 0
    with pytest.raises(ValueError):
        panel.check(answer, rows[-1])
    rows[-1]["targets"]["dial"][2:] = [-1.0] * 39
    (root / "train.json").write_text(json.dumps({"name": "train", "rows": rows}))
    with pytest.raises(ValueError):
        panel.assess(tmp_path / "diagnose", root, singles=True)
    second = panel.assess(tmp_path / "new", root, singles=True)
    assert first["records"]["single-7"] == second["records"]["single-7"]
    assert first["records"]["full"] != second["records"]["full"]
    with pytest.raises(ValueError):
        panel.assess(root / "run", root)


def test_omissions_are_optional_and_missing_support_explicit(tmp_path):
    path, rows = write(tmp_path)
    default = panel.assess(tmp_path / "full", path)
    assert set(default["records"]) == {"full"}
    for row in rows:
        row["inputs"]["wire"] = [0.0] * len(row["time"])
    memo = panel.fitting((path / "proposer_prompt.txt").read_text(), rows)
    assert memo["limits"] and memo["support"] is None
    assert panel.check(memo, inputs(rows[0])) == {
        "unassessed": "constant_fitting_input"
    }


def test_history_radius_uses_only_forcing_and_handles_resume(tmp_path):
    from scripts.graph_diagnosis import coverage

    packet, rows = write(tmp_path)
    out = tmp_path / "distance"
    req = [inputs(rows[1])]
    first = coverage.assess(packet, out, 1 / 32, req)
    assert first == coverage.assess(packet, out, 1 / 32, req)
    assert first["results"]["external"]["effects"]["request-0"]["4.0"]["high"] == 0
    with pytest.raises(ValueError):
        coverage.assess(packet, out, 1 / 20, req)
    with pytest.raises(ValueError):
        coverage.assess(packet, out, 1 / 32, rows)
    small = coverage.assess(packet, tmp_path / "internal", 1 / 32)
    assert len(small["results"]) == 16
