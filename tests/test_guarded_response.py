"""Controlled changes in pulse gain and timing on synthetic training events."""

from copy import deepcopy
from math import exp

import pytest

from autoformalism.research import candidate_fitting as fitting
from autoformalism.staged_topology import content_hash
from scripts import guarded_response as probe
from tests.test_response_timescale import _control, _curves


def _case(*, faster=True, gain=0.3):
    """Pair the pulse with a quiet event and independently vary the baseline."""
    contract, spec, rows, params, _ = _control()
    rows.append(deepcopy(rows[0]) | {"trajectory_id": "train_2"})
    rows[-1]["inputs"]["rain"] = [1, 3, 3, 4, 4, 3, 3, 3]
    for row, curve in zip(rows, _curves(spec, params, rows), strict=True):
        row["targets"]["flow"] = curve.tolist()
    if faster:
        # Exact response for q' = 2 * lift - q with a piecewise linear pulse.
        q2 = 4 * exp(-1)
        q3 = 4 + (q2 - 4) * exp(-1)
        q4 = 4 + (q3 - 8) * exp(-1)
        rows[1]["targets"]["flow"] = [
            1,
            1,
            1 + q2,
            1 + q3,
            *[1 + q4 * exp(-i) for i in range(4)],
        ]
    support = fitting.analyze_support(contract, spec, rows)
    engine = fitting._Engine(contract, spec, rows, support, 100)
    replay = engine.replay({"parameters": params | {"boost": gain}})
    report = fitting._describe(engine, *replay)
    selected = {"stage": "pooled", "start": 0}
    parent = {
        "input_sha256": content_hash([contract, spec, rows]),
        "support": support,
        "seed": 100,
        "selected": selected,
        "fit": report["fit"],
        "attempts": [selected | {"report": report}],
        "numerical_agreement": False,
    }
    return {"contract": contract, "train": rows}, spec, parent


def test_timing_screen_requires_two_starts_and_both_grids(tmp_path, monkeypatch):
    case = _case()
    original = deepcopy(case)
    budget = 90
    menu = probe.investigate(tmp_path, *case, budget)
    assert case == original
    assert not menu["parent_agreement"] and not menu["causal_attribution"]
    assert [p["name"] for p in menu["proposals"]] == ["refit", "separate_rate"]
    calls = 0
    for name, arm in menu["arms"].items():
        assert arm["status"] == "settled"
        assert arm["adequate"] == (name == "split")
        assert [r["start"] for r in arm["starts"]] == [0, 1]
        for record in arm["starts"]:
            shot = record["shot"]
            assert 0 < shot["calls"] <= budget
            if "feasibility" in shot:
                assert (
                    shot["calls"]
                    == shot["prior"]["calls"] + shot["feasibility"]["calls"]
                )
            calls += shot["calls"]
            assert record["terminal_matches"] and not record["violations"]
            first, second = record["replays"]
            assert second["steps"] == 2 * first["steps"]
            for replay in record["replays"]:
                assert replay["shape"]["rise_and_slow_recovery"] == (name == "same")
                assert replay["shape"]["adequate"] == (name == "split")
    assert menu["search_calls"] == calls
    child = menu["proposals"][1]["spec"]
    params = child["formula"]["parameters"]
    assert params["boost"] == pytest.approx(2, abs=1e-3)
    assert exp(params[child["revision"]["rate_parameter"]]) == pytest.approx(
        1, abs=1e-3
    )
    assert params["baseRate"] == case[2]["fit"]["parameters"]["baseRate"]
    monkeypatch.setattr(probe, "_solve", lambda *_: pytest.fail("refit on resume"))
    assert probe.investigate(tmp_path, *case, budget) == menu
    with pytest.raises(ValueError, match="identity"):
        probe.investigate(tmp_path, *case, budget + 1)


def test_gain_repair_stops_before_edit(tmp_path):
    menu = probe.investigate(tmp_path, *_case(faster=False), 90)
    assert list(menu["arms"]) == ["same"] and menu["arms"]["same"]["adequate"]
    (proposal,) = menu["proposals"]
    assert proposal["name"] == "refit"
    assert proposal["spec"]["formula"]["parameters"]["boost"] == pytest.approx(2)


def test_one_nonterminal_start_blocks_revision_even_with_good_replay(
    tmp_path, monkeypatch
):
    solve = probe._solve

    def stopped(engine, ref, anchor, start, *args):
        shot = solve(engine, ref, anchor, start, *args)
        if not start["boost"]:
            return shot | {"terminal_matches": False}
        return shot

    monkeypatch.setattr(probe, "_solve", stopped)
    menu = probe.investigate(tmp_path, *_case(faster=False), 90)
    same = menu["arms"]["same"]
    assert all(r["shape"]["adequate"] for s in same["starts"] for r in s["replays"])
    assert same["status"] == "unresolved" and not menu["proposals"]


def test_coincident_starts_and_changed_complement(tmp_path):
    packet, spec, parent = _case(gain=0)
    menu = probe.investigate(tmp_path, packet, spec, parent, 90)
    assert menu["arms"]["same"]["status"] == "coincident starts"
    assert not menu["proposals"] and not menu["search_calls"]
    packet["train"][1]["targets"]["flow"][3] += 1
    with pytest.raises(ValueError, match="training complement"):
        probe.investigate(tmp_path, packet, spec, parent, 90)


def test_off_event_change_on_fine_grid_blocks_nomination(tmp_path, monkeypatch):
    case = _case(faster=False)
    coarse = max(4, case[2]["fit"]["rk4_substeps"])
    replay = probe._replay

    def changed(engine, params, pair):
        result = replay(engine, params, pair)
        if engine.substeps > coarse and params != case[2]["fit"]["parameters"]:
            return result | {"other": "changed"}
        return result

    monkeypatch.setattr(probe, "_replay", changed)
    menu = probe.investigate(tmp_path, *case, 90)
    assert not menu["proposals"]
    for start in menu["arms"]["same"]["starts"]:
        assert start["terminal_matches"]
        assert start["violations"] == ["off-event forecasts changed"]


def test_release_both_candidates_is_only_a_training_diagnostic(tmp_path, monkeypatch):
    from scripts import check_guarded_response as check

    packet, spec, parent = _case()
    source = tmp_path / "locked"
    root = tmp_path / "check"
    with pytest.raises(ValueError, match="outside"):
        check.run(source, source / "x", "control", 1)

    monkeypatch.setattr(
        check.audit_joint_domain,
        "load_parent",
        lambda *_: (packet["contract"], packet["train"], spec, parent, None),
    )
    monkeypatch.setattr(check.training, "_identity", lambda: {"fixture": 1})
    monkeypatch.setattr(
        check.training.edits, "propose", lambda *_: {"kind": "none", "proposals": []}
    )
    report = check.run(source, root, "control", 1)
    assert set(report["checks"]) == {"refit", "separate_rate"}
    assert all(0 < x["calls"] <= 240 for x in report["checks"].values())
    assert not (root / "model.json").exists()
    monkeypatch.setattr(check, "_release", lambda *_: pytest.fail("recomputed"))
    assert check.run(source, root, "control", 1) == report
    with pytest.raises(ValueError, match="frozen artifact differs"):
        check.run(source, root, "control", 0)
