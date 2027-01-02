"""No sharing post-start observations or fitted starts across internal groups."""

from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.feedback_paths.integrate import inputs
from scripts.graph_completion import blocks, numeric, search, selector
from scripts.graph_completion.offers import CONTINUE, CONTROL
from scripts.independent_verifier.training import Training
from scripts.robust_transfer import backup, menu
from tests.test_graph_completion_numeric import artificial


def test_predictive_comparison_needs_excitation_and_reliable_replays():
    def group(loss, cost):
        def tile(v):
            return {"events": [{"loss": v}], "mean": v, "failed": 0}

        return {
            "comparable": True,
            "scores": {k: tile(cost if k == CONTROL else loss) for k in search.KINDS},
        }

    folds = [group(0.05, 0.1), group(0.02, 0.2), group(0.04, 0.03)]
    eligible, report = selector.predictive(folds)
    assert eligible.keys() == set(search.KINDS) - {CONTROL}
    assert report[CONTINUE]["wins"] == 2
    folds[0]["scores"][CONTINUE]["failed"] = 1
    assert CONTINUE not in selector.predictive(folds)[0]
    assert not selector.predictive([*folds[:2], {"comparable": False}])[0]
    assert not selector.predictive(
        [group(0.0, 1.0), group(0.03, 0.02), group(0.02, 0.01)]
    )[0]


def test_design_and_every_held_prediction_independent_of_omitted_observations(
    tmp_path, monkeypatch
):
    p, _, parent = artificial()
    split = blocks.assignment(p.data)[-1]
    raw = deepcopy(p.data.rows)
    for i in split.omit:
        raw[i]["targets"]["position"][1:] = [25.0] * (len(raw[i]["time"]) - 1)
    altered = replace(p, data=Training.prepare(p.data.brief, raw))
    # Keep this regression inexpensive. The actual numerical parent still fits.
    monkeypatch.setattr(
        search, "_menu", lambda *_: ({k: [] for k in search.KINDS[1:]}, {})
    )

    def run(q, checked):
        return selector._complement(
            q,
            split,
            parent["model"],
            tmp_path / "one",
            tmp_path / "cache",
            "demo",
            checked,
        )

    first = run(p, False)

    def unexpected(*a, **kw):
        raise AssertionError("Launched optimizer on resume")

    monkeypatch.setattr(numeric, "solve", unexpected)
    changed = run(altered, True)
    assert (
        first["forecasts"] == changed["forecasts"]
        and first["result"] == changed["result"]
    )
    assert first["scores"] != changed["scores"]
    (tmp_path / "one/slots/anchor-1.json").write_text("{}")
    with pytest.raises(ValueError):
        run(p, True)


def test_unsupported_and_missing_and_future_labels_fail_closed(tmp_path):
    p, _, m = artificial()
    route = {
        "mode": "combined",
        "primary": backup.name(None),
        "selected": None,
        "alternatives": [],
        "supported": False,
    }
    routes, rec = selector.compare(p, route, tmp_path, tmp_path / "store", "demo")
    assert rec["action"] == "outside_ode_scope" and all(
        q is route for q in routes.values()
    )
    with pytest.raises(ValueError):
        selector.predictions(
            p.data, {CONTROL: m}, [inputs(p.data.rows[0]) | {"targets": {}}]
        )
    with pytest.raises(ValueError, match="interpretation"):
        selector.compare(
            p,
            route
            | {
                "selected": m,
                "primary": backup.name(m),
                "supported": not menu.supported(p, m),
            },
            tmp_path,
            tmp_path / "store",
            "demo",
        )
    with pytest.raises(ValueError, match="Misaligned"):
        selector.measure(
            p.data, [0], p.data.rows, {"ctrl": [{"values": {"position": [12.0]}}]}
        )
