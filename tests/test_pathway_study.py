"""Recovery, tampering and informative versus indistinguishable designs."""

import json

import pytest

from scripts.pathway_assessment import simulation, study


def test_design_is_sealed_and_reusable(tmp_path, monkeypatch):
    first = study.run(tmp_path, smoke=True)
    panels = json.loads((tmp_path / "results.json").read_text())["panels"]
    for name, values in panels.items():
        compatible = values["fixed"]["serial_1"]
        outcomes = compatible["summaries"]["delayed_loss"]["decisions"]
        if name != "controlled_measured":
            assert outcomes.get("support", 0) == 0
            assert values["aliases"]
        else:
            assert not values["aliases"]
        assert values["outside"]["empty"] == 16
        measured = "delayed_loss" in compatible["matched_support_only"]
        assert measured == (name == "controlled_measured")

    def fail(**_):
        pytest.fail("Cache missed")

    monkeypatch.setattr(simulation, "simulate", fail)
    assert study.run(tmp_path, smoke=True) == first
    with pytest.raises(ValueError, match="frozen artifact differs"):
        study.run(tmp_path, smoke=False)
    file = tmp_path / "ordinary_hidden.json"
    sealed = json.loads(file.read_text())
    sealed["value"]["identity_gap"] = 1
    file.write_text(json.dumps(sealed))
    with pytest.raises(ValueError):
        study.run(tmp_path, smoke=True)


def test_empty_control_fails():
    with pytest.raises(ValueError):
        simulation.simulate(
            controlled=True, measured=True, repetitions=0, prior_draws=8
        )
