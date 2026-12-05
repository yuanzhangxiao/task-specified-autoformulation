"""Matched recovery reports compare like-for-like fits on public training events."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import render_endpoint_search as view
from tests.test_witness_memory_product import pulse_case


def test_matched_table_requires_identical_candidates_and_pruning():
    row = {
        "fraction": 0.5,
        "cells": 10,
        "skipped": 1,
        "verified": 3,
        "reversed_eligible": 1,
    }
    group = {"control": {"fractions": [row]}, "constrained": {"fractions": [row]}}
    assert "50%" in view._comparison_table(group)
    group["constrained"]["fractions"] = [row | {"skipped": 2}]
    with pytest.raises(ValueError, match="identical"):
        view._comparison_table(group)


def test_example_uses_first_new_obligation_and_matching_eligible_model():
    missed = {
        "fraction": 0.002,
        "reversed": True,
        "fit_nmse": 0.02,
        "lost_features": [["train_014", "late_change"]],
    }
    unrelated = missed | {"lost_features": [["train_014", "excursion"]]}
    arms = {
        "control": {
            "a": missed,
            "b": missed,
            "c": unrelated,
            "d": missed | {"fraction": 0.1},
        },
        "constrained": {
            "a": {"status": "unresolved"},
            "b": missed | {"eligible": True},
            "d": missed,
        },
    }
    assert view._example(arms, 0.001) == ("b", ["train_014", "late_change"])
    assert view._example(arms, 0.1) is None


def test_contrast_figure_replays_event_weights_and_checks_model(tmp_path):
    model, rows, _ = pulse_case()
    model["latent_state"] = "z"
    data = {r["id"]: r for r in rows}
    ws = {r["id"]: str(w) for r, w in zip(rows, [1, -1, -1, 1], strict=True)}
    target = np.sum([int(ws[k]) * r["targets"]["y"] for k, r in data.items()], axis=0)
    ix = [int(np.argmin(target)), int(np.argmax(target))]
    assert target[ix[0]] < 0 < target[ix[1]]
    row = {
        "id": "example",
        "model": model,
        "realized": 1.0,
        "fraction": 1.0,
        "fit_nmse": 0.0,
        "extrema": [{"predicted": float(target[i])} for i in ix],
    }
    group = {
        "events": list(data),
        "control": {"best": row},
        "constrained": {"best": row},
        "witnesses": [{"time": rows[0]["time"], "observed": target, "weights": ws}],
    }
    html = view._contrast(tmp_path, "group", group, data, "y", "U")
    assert "100%" in html and "fitted equation" in html
    assert (tmp_path / "group-reversal-0.png").read_bytes().startswith(b"\x89PNG")
    row["extrema"][0]["predicted"] += 0.02
    with pytest.raises(ValueError, match="reversal differs"):
        view._contrast(tmp_path, "group", group, data, "y", "U")


def test_inactive_report_requires_no_training_packet(tmp_path):
    sealed_write(
        tmp_path / "summary.json", {"status": "no_experiment", "reason": "no parent"}
    )
    view.render(tmp_path, tmp_path / "absent", tmp_path / "no control")
    assert "no parent" in (tmp_path / "REPORT.html").read_text()


def test_optional_fraction_ceiling_requires_matching_fitting_receipt(tmp_path):
    g = {
        "events": ["train_001"],
        "constrained": {"best": {"id": "00/035/1-2", "realized": 0.002}},
    }
    assert view._ceiling_report(tmp_path, "even", g) == ""
    folder = tmp_path / "even"
    lp = folder / "linear-ceiling"
    sealed_write(folder / "roster.json", {"source_fitting": "upstream"})
    plan = sealed_write(
        lp / "plan.json",
        {"source": "upstream", "group": "even", "fitting_events": g["events"]},
    )
    summary = {
        "plan": plan["artifact_sha256"],
        "counts": {"certified_upper": 1, "unresolved": 1},
        "rows": [
            {
                "rate_index": 35,
                "term": ["a", "a"],
                "rates": [-1, 1],
                "result": {"upper_fraction": 0.0263, "status": "certified_upper"},
            },
            {
                "rate_index": 36,
                "term": ["a", "a"],
                "rates": [-1, 2],
                "result": {"upper_fraction": None, "status": "unresolved"},
            },
        ],
        "grid_upper_fraction": None,
    }
    sealed_write(lp / "summary.json", summary)
    html = view._ceiling_report(tmp_path, "even", g)
    assert "2.63%" in html and "1 remained unresolved" in html
    assert "entire registered grid" not in html and "0.2%" in html
    (folder / "roster.json").unlink()
    sealed_write(folder / "roster.json", {"source_fitting": "wrong fitting receipt"})
    with pytest.raises(ValueError, match="different fitting panel"):
        view._ceiling_report(tmp_path, "even", g)
    (folder / "roster.json").unlink()
    sealed_write(folder / "roster.json", {"source_fitting": "upstream"})
    (lp / "plan.json").unlink()
    sealed_write(
        lp / "plan.json",
        {"source": "elsewhere", "group": "even", "fitting_events": g["events"]},
    )
    with pytest.raises(ValueError, match="different fitting panel"):
        view._ceiling_report(tmp_path, "even", g)
