"""Fitting-only term nomination, shared decay budgets and transfer accounting."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_scalar_intervention_correction as run


def test_generator_only_advances_nominated_products_that_preserve_focus():
    names = ["a", "b", "c"]
    problem = SimpleNamespace(
        model={"names": names},
        events={
            "train_0": SimpleNamespace(signals=np.array([[0, 1, 0], [1, 0, 0]])),
            "train_1": SimpleNamespace(signals=np.array([[0, 0, 0], [1, 0, 0]])),
        },
    )
    panel = {"events": {"train_0": {"nmse": 2}, "train_1": {"nmse": 1}}}

    def row(x, y, supported):
        return {
            "term": {"inputs": [x, y], "centers": [0, 0]},
            "nominated": supported,
            "signature_class": None,
            "evidence": [],
        }

    nom = {
        "fitting_events": list(problem.events),
        "candidates": [
            row("a", "a", True),
            row("a", "b", True),
            row("a", "c", False),
            row("b", "b", True),
            row("b", "c", True),
        ],
    }
    all_rows, families = run.nominate(problem, "a", nom, panel)
    assert [r["reason"] for r in all_rows] == [
        "could_change_protected_response",
        "supported",
        "no_registered_witness_support",
        "supported",
        "outside_focused_mixed_family",
    ]
    # Opposing endpoint pulses overlap strictly between knots in event 0.
    assert families["mixed"]["active_fitting"] == ["train_0"]
    assert families["mixed"]["inactive_nmse_floor"] == 0.5
    assert families["square"]["term"]["inputs"] == ["b", "b"]
    with pytest.raises(ValueError, match="roster"):
        run.nominate(problem, "a", nom | {"fitting_events": ["train_0"]}, panel)


def test_common_decay_design_includes_training_anchor_and_full_span():
    points = [(0.0, 0.01), (-0.4, 1.0), (-1.0, 90)]
    d = run.decay_schedule(points, 2.0, 18)
    assert len(d) == len(set(d)) == 18 and d == sorted(d)
    assert d[0] == 0.01 and d[-1] == 90 and 2.0 in d
    assert run.decay_schedule(points, 0.01, 18)[0] == 0.01
    assert run.decay_schedule([(0.0, 1)], 1.0, 5) == [1.0]
    with pytest.raises(ValueError, match="decay schedule"):
        run.decay_schedule(points, -2, 18)


def test_parent_invariance_audit_fails_for_transferred_offset():
    row = {"id": "train_0", "supplied": {"u": [1, 2], "v": [0, 0]}}
    term = {"inputs": ["u", "v"], "centers": [0, 0]}
    scalar = {"train_0": np.asarray([4.0, 3.5])}
    assert run.event_effects([row], term, scalar, scalar) == {
        "train_0": {"forcing_active": False, "max_change": 0.0}
    }
    with pytest.raises(ValueError, match="inactive"):
        run.event_effects([row], term, scalar, {"train_0": np.asarray([4.0, 3.6])})


def test_verified_fit_reaches_selection_after_independent_original_gate_replay():
    from tests.test_scalar_input_correction import synthetic_reversal

    scalar, problem, bounds = synthetic_reversal()
    rows = [
        {
            "id": k,
            "time": event.time,
            "targets": {"y": event.target},
            "supplied": dict(zip(problem.model["names"], event.signals.T, strict=True)),
        }
        for k, event in problem.events.items()
    ]
    parent, curves = run.panel(scalar, rows, "y", problem.scale)
    protections = {"endpoints": [], "ranges": [], "contrast_bounds": bounds}
    term = {"inputs": ["u", "v"], "centers": [1.0, 2.0]}
    result = run.correction.fit_cell(problem, 0.8, term, **protections)
    info, checked = run.assess(
        result,
        problem,
        rows,
        "y",
        term,
        protections,
        {"model": scalar, "fitting": parent},
        curves,
    )
    assert info["eligible"] and checked["fitting"]["mean_nmse"] < 1e-13
    assert info["event_effects"]["train_0"] == {
        "forcing_active": False,
        "max_change": pytest.approx(0, abs=1e-11),
    }
    with pytest.raises(ValueError, match="replay"):
        run.assess(
            result | {"train_nmse": 1},
            problem,
            rows,
            "y",
            term,
            protections,
            {"model": scalar, "fitting": parent},
            curves,
        )
