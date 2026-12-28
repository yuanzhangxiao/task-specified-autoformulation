"""The integrated review never searches a different participant or changes a grade."""

import json
from copy import deepcopy

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import cli, inputs
from scripts.model_discovery import measurement_review as review
from tests.test_model_discovery_inputs import fresh
from tests.test_model_discovery_units import panel


def review_points(values, limit, *, points=None, other=None):
    example = panel()
    example["observations"]["alpha"] = values
    model = example["models"]["g"]
    if points:
        model["primary"]["coordinates"]["a"] = points
        model["refined"]["coordinates"]["a"] = other if other else points
    return review.compare(example, "g", {} if limit is None else {"alpha": limit})[
        "sensors"
    ]["alpha"]["participants"]["a"]


def test_larger_measurement_class_can_distinguish_scale_from_order():
    data = review_points([2, 4, 3, 4], 0, points=[1, 3, 2, 3])
    assert data["positive_scale"] == "incompatible_under_bands"
    assert data["monotone"] == "compatible_at_fixed_samples"
    assert data["fixed"]["compatible_directions"] == ["increasing"]
    assert data["fixed"]["monotone"]["increasing"]["exact_error"] == "0"
    assert data["fixed"]["monotone"]["decreasing"]["witness"][0]["event"] in {"s", "p"}
    inverse = review_points([3, 1, 2, 1], 0)
    assert inverse["fixed"]["compatible_directions"] == ["decreasing"]
    assert inverse["positive_scale"] == "incompatible_under_bands"


def test_boundary_resolution_and_no_cutoff():
    data = review_points([1, 3, 2, 5], None)
    assert data["monotone"] == data["positive_scale"] == "no_declared_error"
    assert "compatible_directions" not in data["fixed"]
    assert review_points([1, 2, 8, 5], 1)["monotone"] == "incompatible_under_bands"
    assert review_points([3, 3, 3, 3], 5)["monotone"] == "constant_sensor"
    data = review_points([2, 1, 3, 5], 0, points=[1, 2, 3, 5], other=[2, 1, 3, 5])
    assert data["positive_scale"] == data["monotone"] == "sensitive_to_resolution"
    data = review_points([4, 12, 8, 12], 0)
    assert data["positive_scale"] == data["monotone"] == "compatible_at_fixed_samples"
    assert data["fixed"]["positive_scale"]["query"]["gain"]["lower"] == "4"


def test_review_preserves_the_exact_selection_and_no_inferred_sensor(
    tmp_path, monkeypatch, capsys
):
    p = panel()
    audit = tmp_path / "audit"
    tag = ids.write(audit / "sensors.json", p)[ids.DIGEST]
    dossier = ids.write(tmp_path / "interpretation.json", {"mapping": p["mapping"]})
    base = {
        "physical_identity": "unestablished",
        "strategies": {
            "revision": {
                "forecast": {"status": "unresolved", "supported_reading": False}
            }
        },
    }
    packet, request, _ = fresh(tmp_path / "packet")
    t = inputs.load(packet, request).data
    monkeypatch.setattr(review.forecast, "model", lambda *_: (t, {}))
    monkeypatch.setattr(review.evidence, "review", lambda *_: deepcopy(base))
    args = ["review", str(tmp_path), str(tmp_path), "selection", dossier[ids.DIGEST]]
    limits = tmp_path / "limits.json"
    limits.write_text(
        json.dumps({"version": 1, "sensors": tag, "absolute_error": {"alpha": 0.1}})
    )
    with pytest.raises(ValueError, match="tolerance"):
        cli.main([*args, "--limits", str(limits)])
    options = [*args, "--limits", str(limits), "--audit", str(audit), tag]
    cli.main(options)
    result = json.loads(capsys.readouterr().out)
    assert result["physical_identity"] == "unestablished"
    assert result["measurement_scope"]["selection_uses_measurements"] is False
    assert result["preparation"]["rank"] == 1
    selected = result["strategies"]["revision"]["forecast"]
    assert selected["observation_models"]["affine_coordinates"]["status"] == (
        "need_one_hidden_coordinate"
    )
    assert not selected["supported_reading"] and selected["status"] == "unresolved"
    rows = selected["observation_models"]["sensors"]
    assert rows["alpha"]["participants"].keys() == {"a"}
    assert rows["beta"]["positive_scale"] == "no_independent_link"
    assert not rows["beta"]["participants"]
    with pytest.raises(ValueError):
        cli.main([*options[:-1], "bad pin"])
