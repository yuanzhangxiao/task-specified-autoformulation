"""Report protected fitting and certified bounds on public training events."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import render_local_endpoint_rates as view
from tests.test_witness_memory_product import pulse_case


def test_recovery_requires_the_registered_weighted_trajectory(tmp_path):
    model, rows, _ = pulse_case()
    model["latent_state"] = "z"
    data = {r["id"]: r for r in rows}
    w = {r["id"]: str(v) for r, v in zip(rows, [1, -1, -1, 1], strict=True)}
    y = np.sum([int(w[k]) * row["targets"]["y"] for k, row in data.items()], axis=0)
    ix = [np.argmin(y), np.argmax(y)]
    fit = {
        "id": "a",
        "fraction": 1.0,
        "fit_nmse": 0.0,
        "model": model,
        "extrema": [{"predicted": y[i]} for i in ix],
    }
    group = {
        "parent_model": model,
        "best": fit,
        "baseline_best": None,
        "events": list(data),
        "witnesses": [{"observed": y, "time": rows[0]["time"], "weights": w}],
    }
    html = view.contrast_report(tmp_path, "even", group, data, "y", "U")
    assert "100%" in html and "Local grid equation" in html
    assert (tmp_path / "even-contrast-0.png").read_bytes().startswith(b"\x89PNG")
    fit["extrema"][0]["predicted"] -= 0.1
    with pytest.raises(ValueError, match="disagree with the model"):
        view.contrast_report(tmp_path, "even", group, data, "y", "U")
    group["witnesses"][0]["observed"] = np.zeros_like(y)
    with pytest.raises(ValueError, match="disagrees with training events"):
        view.contrast_report(tmp_path, "even", group, data, "y", "U")


def test_rate_map_rejects_wrong_ids_and_renders_unresolved_bounds(tmp_path):
    loc = [
        {"rates": [-1, 1], "upper_fraction": 0.1, "status": "certified_upper"},
        {"rates": [-1, 2], "upper_fraction": None, "status": "unresolved"},
    ]
    fits = {
        "a": {"id": "00/000/1-20", "reversed": True, "eligible": True, "realized": 0.05}
    }
    assert "own color scale" in view.rate_map(tmp_path, "even", loc, fits)
    assert (tmp_path / "even-rate-map.png").read_bytes().startswith(b"\x89PNG")
    fits["a"]["id"] = "00/009/1-20"
    with pytest.raises(ValueError, match="unregistered rate pair"):
        view.rate_map(tmp_path, "even", loc, fits)


def test_only_larger_verified_reversals_within_loss_limit_explain_blockers():
    miss = {
        "id": "first",
        "reversed": True,
        "eligible": False,
        "realized": 0.25,
        "fit_nmse": 0.02,
        "lost_features": [["train_001", "turn_count"]],
    }
    fits = {
        "a": miss,
        "b": miss | {"fit_nmse": 8},
        "c": miss | {"eligible": True},
        "d": miss | {"realized": -0.1},
        "e": {"status": "unresolved"},
    }
    text = view.blocker_report(fits, 0.04)
    assert "1 verified fit" in text and "train_001 turn count" in text
    assert "No verified" in view.blocker_report(fits, 0.3)


def test_no_experiment_requires_no_input_data(tmp_path):
    sealed_write(
        tmp_path / "summary.json", {"status": "no_search", "reason": "No rates"}
    )
    view.render(tmp_path, tmp_path / "unused")
    assert "No rates" in (tmp_path / "REPORT.html").read_text()


def test_selection_receipt_must_match_the_sealed_choice(tmp_path):
    assert view.selection_audit(tmp_path, {}, {}) == ""
    sealed_write(
        tmp_path / "selection-audit.json", {"choice": "different", "plan": "p"}
    )
    with pytest.raises(ValueError, match="different forecast choices"):
        view.selection_audit(tmp_path, {"choice": "c", "plan": "p"}, {})
