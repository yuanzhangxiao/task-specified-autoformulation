"""Keep measured recoveries and per-rate impossibility bounds distinct."""

from pathlib import Path

from scripts.render_memory_fraction_search import (
    _bounds,
    _labels,
    _outcome,
    _pruning,
    fraction_plot,
)


def test_fraction_summary_uses_only_reversed_shape_passing_fit():
    group = {
        "fractions": [{"fraction": 1 / 32}, {"fraction": 1 / 2}],
        "best": {"id": "a", "fit_nmse": 0.027, "realized": 0.1},
        "closest": {
            "id": "b",
            "fit_nmse": 0.08,
            "realized": 0.5,
            "lost_features": [["train_000", "late_change"]],
        },
    }
    text = _outcome(group)
    assert "10%" in text and "50%" in text and "1 feature" in text
    assert len(_labels(group)) == 2
    group["closest"] = group["best"]
    assert len(_labels(group)) == 1
    group["best"] = None
    assert "No verified fit" in _outcome(group)


def test_rate_bound_must_cover_all_terms_to_exclude_a_rate():
    def entry(idx, ceilings):
        return {
            "rate_index": idx,
            "rates": [0.1, 1],
            "ceilings": [
                {"status": "certified_upper", "upper_fraction": x} for x in ceilings
            ],
        }

    text = _bounds(
        {
            "rate_bounds": [
                entry(0, [0.2]),
                entry(0, [0.8]),
                entry(1, [1.4]),
                entry(2, [0.8, 0.1]),
            ]
        }
    )
    assert "1 of 3 tested rate pairs" in text
    assert "full reversal at 2" in text
    assert "Relaxed fraction upper bound" in text


def test_fraction_plot_and_reference_audit(tmp_path: Path):
    row = {
        "fraction": 0.2,
        "skipped": 2,
        "verified": 4,
        "eligible": 1,
        "reversed_eligible": 1,
    }
    png = tmp_path / "fraction.png"
    fraction_plot(
        png, [row, row | {"fraction": 0.5, "eligible": 0, "reversed_eligible": 0}]
    )
    assert png.read_bytes().startswith(b"\x89PNG")
    output = _pruning(
        {
            "cells": 8,
            "separate_audit_fits": 2,
            "eligible_ids_equal": True,
            "choices_equal": False,
        }
    )
    assert "Yes" in output and "No" in output
