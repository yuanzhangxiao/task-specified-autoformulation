"""Typed replay and the extra, locally staged proposal requests."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts import prompt_20b_transport as provider
from scripts.curve_families import run
from scripts.shape_screen import audit, controls, coupled, flow, safeguards
from tests.test_curve_family_experiment import setup
from tests.test_prompt_20b_transport import reply
from tests.test_prompt_20b_transport import run as worker

pytest.importorskip("casadi")


def test_requests_preserve_one_site_and_multi_target_residuals(tmp_path):
    design = controls.schedules(2)
    law = controls.model(design)
    rows = [{"targets": y} for y in controls.simulate(design, "@z")]
    aliases = {"z": "@z"}
    spec = {
        "graph": {
            "variable_types": {"z": "differential"},
            "sources": {"z": ["z", "u"]},
        },
        "formula": {"equations": {"z": "-z+0.6*u"}, "parameters": {"private": 52}},
    }
    packet = coupled.packet("Input u.", spec, rows, law, 0, 4, aliases)
    body = json.loads(packet["messages"][1]["content"])
    assert body["selected_rate"] == "z"
    assert body["available_arguments"] == ["u", "z"]
    bins = body["training_bins"]["u"]
    assert set(next(x for x in bins if x)["mean"]) == {"y", "q"}
    assert sum(x["count"] for x in bins if x) == 320
    assert "private" not in packet["messages"][1]["content"]
    with pytest.raises(ValueError, match="additive rate"):
        coupled.packet("Input u.", spec, rows, law, 3, 4, aliases)
    with pytest.raises(ValueError, match="Unregistered"):
        spec["graph"]["sources"]["z"].pop()
        coupled.packet("Input u.", spec, rows, law, 0, 4, aliases)
    provider.prepare(tmp_path / "20b", {"e00": packet}, keep_order=True)
    manifest = {"tasks": {"case": {"label": "e00"}}}
    with pytest.raises(ValueError, match="Incomplete"):
        run.suggestions(tmp_path, manifest)
    worker(
        tmp_path / "20b",
        lambda _, a: reply(
            a, '{"first":"X/(1+Y**2)","second":"wrong","third":"X/(1+Y**2)"}'
        ),
    )
    assert run.suggestions(tmp_path, manifest)["e00"]["forms"] == ["X/(1+Y**2)"]


def test_materialization_changes_only_a_declared_expression():
    spec = setup()["case"]["spec"]
    orig = deepcopy(spec)
    port = flow.Port("out", ("u", "v"), ("out",), "rate")
    item = {
        "binding": {"arguments": ["u", "v"], "family": "X/(1+Y**2)", "scale": 3},
        "gain": 0.8,
        "best": {"fraction": 0.25},
    }
    updated, change = safeguards.materialize(
        spec, {"y": "out"}, port, {"u": [0.0, 1.0], "v": [1.0, 3.0]}, item
    )
    assert orig == spec
    assert change["value"] == 0.2 and updated["graph"] == spec["graph"]
    assert updated["formula"]["initializers"] == spec["formula"]["initializers"]
    assert change["coefficient"] in updated["formula"]["equations"]["y"]
    item["binding"]["arguments"] = ["u", "unknown"]
    with pytest.raises(ValueError, match="New source"):
        safeguards.materialize(
            spec, {"y": "out"}, port, {"u": [0.0, 1.0], "unknown": [1.0, 2.0]}, item
        )
    item["binding"]["arguments"] = ["u", "v"]
    with pytest.raises(ValueError, match="Invalid coordinate"):
        safeguards.materialize(
            spec, {"y": "out"}, port, {"u": [0.0, np.inf], "v": [1.0, 2.0]}, item
        )


def test_screen_precedes_any_requests():
    considered = {"action": "ask", "outputs": ["u", "w"], "locations": ["u"]}
    assert coupled.eligibility(considered) == "inspect"
    assert (
        coupled.eligibility(considered | {"locations": ["v", "u"]})
        == "unresolved location"
    )
    assert coupled.eligibility(considered | {"action": "starter"}) == "no request"
    assert (
        coupled.eligibility(considered | {"outputs": ["y"]})
        == "original one-output comparison"
    )


def test_gain_shrinkage_counts_rejections_and_keeps_original(monkeypatch):
    item = {
        "trials": [
            {"fraction": 0.25, "loss": 0.6},
            {"fraction": 0.5, "loss": 0.55},
            {"fraction": 1.0, "loss": 0.4},
        ]
    }

    def mock_assess(*args):
        val = args[4]["best"]
        if val["fraction"] == 0.5:
            return {"status": "eligible for refit", "audit": {"nmse": val["loss"]}}
        return {"status": "flagged", "violations": ["example"]}

    monkeypatch.setattr(safeguards, "assess", mock_assess)

    def check(baseline):
        return audit.backtrack(
            {}, {}, None, {}, item, {"nmse": baseline}, 2, lambda i, fn: fn()
        )

    result = check(0.7)
    assert result["passed"] and len(result["attempts"]) == 2 and result["loss"] == 0.55
    assert check(0.49) == {
        "passed": False,
        "attempts": [
            {
                "fraction": 1.0,
                "loss": 0.4,
                "status": "flagged",
                "violations": ["example"],
            }
        ],
        "loss": 0.49,
    }
