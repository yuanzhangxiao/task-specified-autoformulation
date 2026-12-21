"""A synthetic generator and a model chooser must stay separate."""

from copy import deepcopy

import pytest

from scripts.interaction_evidence import forecast, selection, transfer


def test_fits_see_no_fresh_events_or_truth(monkeypatch):
    box = transfer.training(5)
    ideas = {"catalog": ["tanh(X-Y)"], "surface": ["X/(1+Y**2)"], "reassigned": []}

    def forbidden(*args, **kwargs):
        raise RuntimeError("Unexpected access to generation")

    monkeypatch.setattr(transfer, "simulate", forbidden)
    monkeypatch.setattr(transfer, "formula", forbidden)
    result = selection.fit(box, ideas)
    values = result["arms"]
    assert values["catalog_combined"]["exhaustive"]["training"][-1] < 1e-12
    assert len(values["catalog_combined"]["exhaustive"]["terms"]) == 1
    assert values["reassigned_combined"]["bindings"] == 0
    assert (
        values["reassigned_combined"]["exhaustive"]["training"][-1] == result["parent"]
    )
    assert (
        values["surface_combined"]["exhaustive"]["training"][-1]
        <= values["wide"]["exhaustive"]["training"][-1] + 1e-12
    )
    invalid = deepcopy(box)
    invalid["slots"].pop("u")
    with pytest.raises(ValueError, match="affine"):
        selection.fit(invalid, ideas)
    with pytest.raises(ValueError):
        selection.fit(box, {"surface": ["np.sin(X)"]})


def test_numerical_shape_match_uses_all_argument_orders():
    coords = transfer.training(0)["slots"]
    assert forecast.similarity(coords, ["-2*sin(Y+X)"], "sin(X+Y)")["match"]
    assert not forecast.similarity(coords, ["sin(X-Y)", "sin(X)+sin(Y)"], "sin(X+Y)")[
        "match"
    ]
    assert not forecast.similarity(coords, [], "sin(X+Y)")["match"]


def test_frozen_selection_scores_hidden_law_on_other_test_fixture(monkeypatch):
    # An unrelated schedule seed keeps the study's evaluation draw unopened.
    monkeypatch.setattr(transfer, "FRESH", 71)
    box = transfer.training(9)
    ideas = {
        "catalog": ["X*Y"],
        "surface": [transfer.formula(9)],
        "reassigned": ["sin(X)"],
    }
    choices = selection.fit(box, ideas)
    trial = {"case": 9, "round": 0, "chosen": choices, "ideas": ideas}
    out = forecast.score_case(9, [trial])
    assert out["oracle"]["fresh"] < 1e-11
    assert out["rows"][0]["arms"]["surface_combined"]["exhaustive"]["fresh"] < 1e-11
    assert out["rows"][0]["ideas"]["surface"]["match"]["match"]
    assert out["rows"][0]["arms"]["catalog_combined"]["exhaustive"]["fresh"] > 1e-9
    with pytest.raises(ValueError):
        forecast.score_case(9, [trial | {"case": 8}])
