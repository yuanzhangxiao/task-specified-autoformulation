"""The figure distinguishes confirmed reruns, fallbacks and absent trials."""

import csv

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import plot_guarded_effects as plot
from tests.test_continue_guarded_response import _row


def test_receipt_chain_requires_training_and_two_starts(tmp_path):
    root = tmp_path / "effects"
    plan = sealed_write(
        root / "plan.json",
        {
            "training_only": True,
            "export": False,
            "source": "source",
            "protection": "effects",
        },
    )["artifact_sha256"]
    results = {}
    for name, starts in zip(plot.CASES, ((0, 1), (0, 0)), strict=True):
        stage = plot.release._summarize([_row(i) for i in starts])
        record = sealed_write(
            root / name / "record.json", {"plan": plan, "history": [stage]}
        )
        results[name] = {"record": record["artifact_sha256"]}
    sealed_write(
        root / "summary.json",
        {"plan": plan, "diagnostic_only": True, "results": results},
    )
    assert plot._history(root, "source", "p00-both")[0]["agreement"]
    with pytest.raises(ValueError, match="receipts"):
        plot._history(root, "other", "p00-both")
    with pytest.raises(ValueError, match="two-start"):
        plot._history(root, "source", "p01-both")


def test_fallback_and_nonterminal_labels():
    row = _row(0)
    assert plot._status(row, {}, True) == "Agreed"
    assert plot._status(row, {}, False) == "Unconfirmed"
    row["violations"] = ["cap"]
    assert plot._status(row, {}, False) == "Rejected"
    row["terminal_matches"] = False
    row["violations"] = []
    assert plot._status(row, {}, False) == "Nonterminal"
    assert plot._status(row, row["shot"]["parameters"], False) == "Fallback"
    del row["report"]
    assert plot._status(row, {}, False) == "Unavailable"


def test_observed_pair_and_unavailable_rows_are_preserved(tmp_path):
    curves = [
        {"trajectory_id": f"train_{i}", "time": [44, 60], "observed": {"I": y}}
        for i, y in (("003", [9, 16]), ("015", [25, 14]))
    ]
    trace = plot._trace(curves, "observed")
    assert trace == {44: 16, 60: -2}
    plot._write([{"trace": trace}, {"status": "Unavailable"}], tmp_path)
    with (tmp_path / "guarded-effects.csv").open() as f:
        obs, failed = csv.DictReader(f)
    assert float(obs["delta_I_60min"]) == -2
    assert failed["status"] == "Unavailable" and not failed["delta_I_60min"]
    curves[0]["time"][1] = 61
    with pytest.raises(ValueError, match="times"):
        plot._trace(curves, "observed")


def test_incomplete_removal_panel_cannot_confirm_preservation():
    a = {"status": "scored", "peak_delta": 2}
    b = a | {"peak_delta": 1}
    ref = {"event_1": a, "event_2": b}
    assert plot._retained(ref, {"event_1": b, "event_2": a}) == 0.5
    assert plot._retained(ref, {"event_1": b}) is None
    assert plot._retained(ref, ref | {"event_2": {"status": "unverified"}}) is None


def test_sensitivity_is_separate_and_requires_two_accepted_terminals():
    from tests.test_intervention_guards import _example

    engine, ref = _example()
    engine.guarded = True
    attempts = []
    for i, vector in enumerate(engine.starts):
        start = dict(zip(engine.keys, vector.tolist(), strict=True))
        trial = plot.release._attempt(engine, ref, [], 100, start, "effects")
        attempts.append(trial | {"initial": start, "start": i})
    stage = plot.release._summarize(attempts)
    evidence = plot._evidence(engine, stage)
    assert evidence["feedback"]["supported_by_terminals"]
    assert evidence["information"]["sensitivity"]["rank"] == 2
    control = plot._zero_gain(engine, attempts[0])["boost"]
    assert control["with_gain"] < control["without_gain"]
    assert control["gain"] == attempts[0]["shot"]["parameters"]["boost"]
    assert control["loss_increase_on_removal"]["train_1"] > 0
    assert stage == plot.release._summarize(attempts)
    attempts[1]["violations"] = ["parent/event"]
    stopped = plot._evidence(engine, plot.release._summarize(attempts))
    assert stopped["information"] is None and "feedback" not in stopped


def test_absolute_output_requires_review_and_same_observations(tmp_path):
    from copy import deepcopy

    curves = [
        {
            "trajectory_id": f"train_{i:03}",
            "time": list(range(301)),
            "observed": {k: list(range(301)) for k in ("I", "Gp")},
            "predicted": {k: list(range(301)) for k in ("I", "Gp")},
        }
        for i in (3, 11, 12, 15)
    ]
    original = {"curves": curves, "case": "p00-both", "arm": "restricted"}
    row = deepcopy(original) | {
        "final": True,
        "start": 0,
        "arm": "with-parent/effects",
        "review": "unavailable",
        "status": "Agreed",
    }
    plot._absolute([original, row], tmp_path)
    assert not list(tmp_path.iterdir())
    row["review"] = "verified"
    plot._absolute([original, row], tmp_path)
    with (tmp_path / "absolute.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 8 * 301
    saved = (tmp_path / "absolute.csv").read_bytes()
    row["curves"][0]["observed"]["I"][0] = -1
    with pytest.raises(ValueError, match="Changed observations"):
        plot._absolute([original, row], tmp_path)
    assert (tmp_path / "absolute.csv").read_bytes() == saved
