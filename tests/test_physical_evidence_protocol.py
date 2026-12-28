import json

import numpy as np
import pytest

from scripts.physical_evidence import decision, example, protocol
from scripts.physical_evidence.geometry import Panel, Policy, Space


def sample():
    d = example.inputs()
    d.pop("outside_mass")
    return d


def test_standalone_example(tmp_path):
    trial = example.run(tmp_path)
    assert trial["decision"]["status"] == "measurement_endorsed"
    assert trial == example.run(tmp_path, verify=True)


def test_protocol_end_to_end_and_mutations(tmp_path):
    q = sample()
    root = tmp_path / "out"
    a, b = tmp_path / "design.json", tmp_path / "y.json"
    a.write_text(json.dumps(q))
    v = protocol.run(root, a)
    assert v["status"] == "planned"
    plan = json.loads((root / "plan.json").read_text())
    assert plan["integer_bracket"]["first_sufficient"] == 1
    assert protocol.run(root, a, verify=True) == v
    assert json.loads((root / "plan.json").read_text())["pilot_coefficients"][0] == (
        pytest.approx([3, -2])
    )
    pin = v["plan"]
    y = (
        3
        - 2 * np.linspace(-1, 1, 24)
        + np.random.default_rng(4).normal(0, 0.1, (2, 24))
    )
    observation = {
        "plan_sha256": pin,
        "sensor": "probe",
        "positions": q["positions"],
        "readings": y.tolist(),
    }
    b.write_text(json.dumps(observation))
    with pytest.raises(ValueError, match="external"):
        protocol.run(root, a, measurement=b, pin="1" * 64)
    r = protocol.run(root, a, measurement=b, pin=pin)
    assert r["status"] == "measurement_endorsed"
    assert protocol.run(root, a, measurement=b, pin=pin, verify=True) == r
    assert json.loads((root / "assessment.json").read_text())["causal_role"] == (
        "not_assessed"
    )
    for change in (
        {"sensor": "renamed"},
        {"positions": q["positions"][::-1]},
        {"readings": [y[0].tolist()] * 2},
        {"readings": [y[0].tolist()]},
        {"readings": (2 * y).tolist()},
    ):
        b.write_text(json.dumps(observation | change))
        with pytest.raises(ValueError):
            protocol.run(root, a, measurement=b, pin=pin)
    a.write_text(json.dumps(q | {"tolerance": 0.21}))
    with pytest.raises(ValueError):
        protocol.run(root, a)


def test_design_conservatively_withholds_ambiguous_or_aliased_claims():
    q = sample()
    for change in (
        {"link": "ambiguous"},
        {"link": "unlinked"},
        {"link": "unsupported"},
        {"pilot_readings": [0.1] * 12},
        {"rivals": [q["proposed"] | {"label": "copy"}]},
    ):
        assert (
            protocol.plan_body(protocol.Question(**(q | change)))["status"]
            == "withheld"
        )
    with pytest.raises(ValueError, match="disjoint"):
        protocol.plan_body(
            protocol.Question(**(q | {"pilot_ids": q["positions"][:12]}))
        )
    with pytest.raises(ValueError, match="Extra inputs"):
        protocol.Question(**q, later_values=[0.3])
    with pytest.raises(ValueError, match="identify"):
        decision.calibrate(np.ones(4), np.arange(4), np.arange(5))


def test_assessment_withheld_at_alias_or_unsupported_calibration():
    x = np.arange(10)
    panel = Panel((Space.affine("a", x), Space.affine("b", x + 2)))
    rule = Policy(1, 0.05, 0.95)
    assert decision.clean(panel, x, rule)["status"].startswith("unseparated")
    assert decision.assessment(panel, None, x, 0.1, rule)["status"] == "withheld"
