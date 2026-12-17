"""Alternate upstream responses in the same synthetic heating experiment."""

import pytest

from autoformalism.research import (
    candidate_fitting,
    fit_protection,
    indirect_refit,
    transfer_revision,
)
from autoformalism.research import transfer_recovery as recovery
from tests.test_heat_transfer import study


def study_pool(
    efficiencies: tuple[float, float] = (1.0, 1.05),
) -> tuple[dict, dict, list[dict], list[dict], list[dict]]:
    """Replay two fitted vectors against the same graph and fixed observations."""
    contract, spec, rows, params, _ = study()
    spec["formula"]["equations"]["coil"] = "(1.5 + efficiency*power - coil) / 3"
    spec["formula"]["parameters"] = params | {"efficiency": 1.0}
    options = [params | {"efficiency": gain} for gain in efficiencies]
    engine = indirect_refit._engine(contract, spec, rows, 4)
    anchors = [
        candidate_fitting._describe(engine, *engine.replay({"parameters": p}))
        for p in options
    ]
    return contract, spec, rows, options, anchors


def test_equal_equations_different_adequate_upstream_predictions():
    _, _, _, options, anchors = study_pool()
    exact, boosted = anchors
    assert exact["fit"]["formula_sha256"] == boosted["fit"]["formula_sha256"]
    assert exact["contrasts"]["scope"] == boosted["contrasts"]["scope"]
    for params, report in zip(options, anchors, strict=True):
        assert report["fit"]["parameters"] == params
        assert not report["reasons"]
        pulses = [p for p in report["contrasts"]["pairs"] if p["target"] == "coil"]
        assert len(pulses) == 2
        for p in pulses:
            assert p["adequate"]
            assert p["predicted"] / p["observed"] == pytest.approx(params["efficiency"])
    # Higher power offsets the weak room response, reducing the overall loss
    # at the cost of spoiling the coil and shield forecasts.
    assert boosted["nmse"] < exact["nmse"]
    assert {"coil", "shield"} <= set(fit_protection.violations(exact, boosted))
    assert fit_protection.violations(boosted, exact) == [
        "train_cold_on/room",
        "train_warm_on/room",
    ]


def test_room_revision_can_satisfy_both_references_only_with_preserved_coil():
    contract, spec, rows, options, anchors = study_pool()
    exact, boosted = anchors
    # First confirm that a genuine repair of the boosted fit passes its own
    # guards. A room-only edit cannot repair the coil once the first anchor
    # is restored, even if we allow arbitrary improvement in the room.
    alone = transfer_revision.run(contract, spec, rows, options[1], [boosted])
    passing = [
        r
        for child in alone["paths"][0]["children"]
        for r in child["trials"]
        if r["status"] == "review_child"
    ]
    assert passing
    coil_limit = fit_protection.limits(exact)["per_target"]["coil"]
    for trial in passing:
        assert trial["other_channels_unchanged"]
        assert trial["per_target"]["coil"] > coil_limit + fit_protection.ROUND_OFF

    together = transfer_revision.run(contract, spec, rows, options[0], anchors)
    assert together["status"] == "review_child"
    assert any(
        r["status"] == "review_child"
        and r["other_channels_unchanged"]
        and r["lost"] == [[], []]
        for child in together["paths"][0]["children"]
        for r in child["trials"]
    )


def test_symmetric_efficiency_errors_remove_the_frozen_channel_conflict():
    _, _, _, _, (low, high) = study_pool((0.95, 1.05))
    for channel in ("coil", "shield"):
        assert low["per_target"][channel] == pytest.approx(high["per_target"][channel])
        for event in low["events"]:
            assert low["events"][event][channel] == pytest.approx(
                high["events"][event][channel]
            )


def _sources(spec, anchors):
    """Give each source only its own original reference and fitted vector."""
    return {
        label: recovery.Source(spec, {"selected": ref["fit"]}, [ref])
        for label, ref in zip(("one", "two"), anchors, strict=True)
    }


def test_recovery_combines_limits_and_is_independent_of_source_order():
    contract, spec, rows, _, anchors = study_pool()
    sources = _sources(spec, anchors)
    result = recovery.run(contract, rows, sources)
    assert result == recovery.run(contract, rows, dict(reversed(sources.items())))
    assert result["training_only"] and not result["promoted"]
    assert result["status"] == "review_child"
    branches = result["branches"]
    assert len(branches) == 2
    assert {b["arm"] for b in branches} == {"selected"}
    by_source = {b["source"]: b for b in branches}
    # The exact coil branch can change room dynamics to meet both references.
    assert by_source["one"]["status"] == "review_child"
    assert "parallel_cooperative" in by_source["one"]["passing"]
    assert not by_source["one"]["frozen_losses"]
    # Even though its mean error was lower, the boosted branch has already
    # missed the coil and shield caps before changing the room equation.
    assert by_source["two"]["status"] == "incompatible_frozen_upstream"
    assert by_source["two"]["frozen_losses"]
    assert not by_source["two"]["passing"]


def test_recovery_deduplicates_replays_but_keeps_distinct_equal_error_fits():
    contract, spec, rows, _, anchors = study_pool((0.95, 1.05))
    sources = _sources(spec, anchors)
    sources["repeat"] = recovery.Source(
        spec, {"selected": anchors[0]["fit"]}, [anchors[0]]
    )
    result = recovery.run(contract, rows, sources)
    assert result["training_only"] and not result["promoted"]
    assert result["status"] == "review_child"
    branches = result["branches"]
    assert len(branches) == 3
    (duplicate,) = [b for b in branches if b["status"] == "duplicate"]
    assert duplicate["source"] in {"one", "repeat"}
    # The two distinct forecasts have equal upstream squared errors. Neither
    # should be eliminated just because they tie on a fit statistic.
    distinct = [b for b in branches if b["status"] != "duplicate"]
    assert {b["source"] for b in distinct} == {"one", "two", "repeat"} - {
        duplicate["source"]
    }
    for branch in distinct:
        assert branch["status"] == "review_child"
        assert "parallel_cooperative" in branch["passing"]
        assert not branch["frozen_losses"]
    swaps = result["swaps"]
    # A feasible intermediate can qualify for review without reaching a
    # terminal fit. The swap diagnostic uses only a settled first start.
    expected = {
        b["checkpoint"]
        for b in distinct
        if any(
            a["family"] == "parallel_cooperative"
            and a["start"] == 0
            and a["terminal_matches"]
            for a in b["audited"]
        )
    }
    assert expected and {r["receiver"] for r in swaps} == expected
    assert all(r["diagnostic_only"] and r["status"] == "replayed" for r in swaps)
    assert all(set(r["changed"]) == {"efficiency"} for r in swaps)
    assert all(r["before"] != r["after"] for r in swaps)
