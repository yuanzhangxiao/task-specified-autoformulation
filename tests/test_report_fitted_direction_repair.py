"""Render selected and abstained repairs, and reject mismatched scores or splits."""

from pathlib import Path

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.report_fitted_direction_repair import _meal_effects, render


def _receipts(
    root: Path, *, selected: bool = False, nmse: float = 0.0, event: str = "train_003"
) -> None:
    """Seal a parent and a positive-direction candidate with two observed samples."""
    y = [2, 3]
    events = {event: {"time": [0, 1], "targets": {"Gp": y}}}
    curves = sealed_write(
        root / "curves.json",
        {
            "events": events,
            "predictions": {k: {event: {"Gp": y}} for k in ("p", "child")},
        },
    )
    panel = {
        "events": {event: {"targets": {"Gp": {"nmse": nmse}}, "mean": nmse}},
        "mean": nmse,
        "by_target": {"Gp": nmse},
        "hard_issues": [],
        "shape_failures": 0,
        "shape_checks": 1,
    }
    rows = []
    for key in ("p", "child"):
        passed = key == "child"
        result = "pass" if passed else "fail"
        signs = {
            "status": result,
            "findings": [
                {
                    "id": "meal_pathway",
                    "status": result,
                    "reason": "Direction supported" if passed else "Opposite direction",
                    "witness": {
                        "time": 0,
                        "gain": 1 if passed else -1,
                        "derivative_order": 1,
                        "event": event,
                    },
                }
            ],
        }
        rows.append(
            {
                "id": key,
                "kind": "constrained" if passed else "anchor",
                "model": None,
                "panels": dict.fromkeys(("fit", "diagnosis", "confirmation"), panel),
                "directions": dict.fromkeys(
                    ("fit", "diagnosis", "confirmation"), signs
                ),
                "eligible": {"diagnosis": selected and passed, "confirmation": False},
                "protection": {
                    "confirmation": {
                        "lost": [
                            {"event": event, "target": "Gp", "feature": "turn_count"}
                        ]
                    }
                },
            }
        )
    sealed_write(
        root / "summary.json",
        {
            "task": "T2",
            "anchor_id": "p",
            "diagnostic_id": "child",
            "selected": "child" if selected else None,
            "accepted": False,
            "decision_reasons": ["A protected turn was lost."],
            "split": {
                "fit": ["train_000"],
                "diagnosis": ["train_001"],
                "confirmation": [event],
            },
            "scales": {"Gp": 1},
            "rule": {"source": "meal", "target": "Gp", "expected_sign": 1},
            "candidates": rows,
            "curves_sha256": curves["artifact_sha256"],
        },
    )


@pytest.mark.parametrize("selected", [False, True])
def test_report_shows_parent_and_constrained_comparison_on_abstention(
    tmp_path, selected
):
    _receipts(tmp_path, selected=selected)
    html = render(tmp_path).read_text()
    assert (
        "Abstained after confirmation" in html
        if selected
        else ("Abstained at diagnosis" in html)
    )
    assert ("Selected" if selected else "Constrained comparison") in html
    assert "Opposite direction" in html and "A protected turn was lost." in html
    assert "train_003 Gp turn count" in html and "data:image/png;base64," in html
    assert (tmp_path / "confirmation.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize(
    ("nmse", "event", "message"),
    [(1.0, "train_003", "NMSE differs"), (0.0, "val_003", "training events")],
)
def test_report_rejects_split_or_curve_score_mismatch(tmp_path, nmse, event, message):
    _receipts(tmp_path, nmse=nmse, event=event)
    with pytest.raises(ValueError, match=message):
        render(tmp_path)


def test_report_can_show_early_abstention_without_confirmation(tmp_path):
    sealed_write(
        tmp_path / "summary.json",
        {
            "task": "T2",
            "accepted": False,
            "rule": None,
            "candidates": [],
            "decision_reasons": ["No eligible original first fit"],
        },
    )
    html = render(tmp_path).read_text()
    assert (
        "Abstained before repair" in html and "No eligible original first fit" in html
    )
    assert not (tmp_path / "confirmation.png").exists()


def test_conditional_meal_amount_requires_an_isolated_exogenous_gain():
    source = "meal_rate_g_per_min"
    term = {"channels": [source], "kind": "level", "coefficient": -0.25}
    model = {"supplied": [source], "terms": {"Gp": [term]}}
    data = {"p": {"model": model}}
    rule = {"source": source, "target": "Gp"}
    assert "-22.500" in _meal_effects({"p": "Parent"}, data, rule)
    model["terms"]["Gp"].append(
        {"channels": ["Gp"], "kind": "level", "coefficient": -1}
    )
    assert _meal_effects({"p": "Parent"}, data, rule) == ""
