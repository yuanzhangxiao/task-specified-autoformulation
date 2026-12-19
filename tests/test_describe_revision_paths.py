"""Read-only graph explanations for already completed revision comparisons."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import describe_revision_paths as path
from tests.test_coupled_blocks import _case
from tests.test_score_matched_revisions import panel as panel


def _model():
    spec, fit, _, _ = _case()
    return {"spec": spec, "fit": fit}


def _bind(model):
    spec, fit = model["spec"], model["fit"]
    graph = spec["graph"]
    formula = solver.validate_formula(graph, spec["formula"])
    fit.update(
        graph_sha256=content_hash(graph),
        formula_sha256=content_hash(formula),
        effective_sources=solver._effective_sources(graph, formula, fit["parameters"]),
    )


def test_paths_link_feedback_and_shared_parameters_to_outputs():
    old = _model()
    child = deepcopy(old)
    spec = child["spec"]
    spec["graph"]["sources"]["meter"].append("display")
    spec["formula"]["equations"]["meter"] += " + extra*display"
    spec["formula"]["parameters"]["extra"] = 0.0
    child["fit"]["parameters"].update(extra=0.2, common=0.9)
    _bind(child)
    frozen = deepcopy((old, child))
    eq = path.graph(child)["equations"]
    assert eq["meter"]["cycle"] == ["display", "meter"]
    assert eq["alarm"]["upstream"]["relay"] == ["relay", "display", "meter", "alarm"]
    assert eq["meter"]["upstream"]["drive"] == ["drive", "meter"]
    delta = path.changes(old, child)
    assert delta["new_parameters"] == ["extra"]
    assert delta["edited_equations"] == ["meter"]
    assert delta["outputs"]["alarm"]["from_edited_equations"] == [["meter", "alarm"]]
    assert delta["outputs"]["alarm"]["from_existing_parameters"] == [
        {
            "changed": ["common"],
            "owners": ["display", "meter"],
            "path": ["meter", "alarm"],
        }
    ]
    assert frozen == (old, child)


def test_distinguish_declared_edge_from_active_and_reject_unbound_models():
    child = _model()
    child["fit"]["parameters"]["slope"] = 0.0
    with pytest.raises(ValueError, match="inconsistent export"):
        path.graph(child)
    _bind(child)
    eq = path.graph(child)["equations"]
    assert "meter" in eq["display"]["inactive_sources"]
    assert "display" not in eq["meter"]["paths"]
    assert "display" in eq["meter"]["possible_paths"]
    assert "meter" not in eq["display"]["upstream"]


def test_initial_change_is_not_reported_as_an_equation_gain():
    a, b = _model(), _model()
    b["fit"]["parameters"]["seed"] = 1.2
    _bind(b)
    with pytest.raises(ValueError, match="initializers"):
        path.changes(a, b)


def test_unknown_measurements_are_distinct_from_zero_deltas():
    row = {
        "status": "forecast",
        "time": [0, 1],
        "observed": {"signal": [1, 3]},
        "per_target": {"signal": 0.2},
        "landmarks": {
            "signal": {
                "rmse": 1.0,
                "late_rmse": 1.0,
                "final_error": -1.0,
                "peak": {"lag": 0},
                "dip": {"lag": None},
            }
        },
    }
    after = deepcopy(row)
    after["landmarks"]["signal"].update(late_rmse=0.8, final_error=-0.5, dip={"lag": 2})
    after["per_target"]["signal"] = 0.3
    rows = {"control": row, "revision": after, "baseline": row}
    stats = path._measure(rows)["by_output"]["signal"]["revision_minus_control"]
    assert stats["dip_absolute_lag"] is None
    assert stats["peak_absolute_lag"] == 0
    assert stats["late_rmse"] < 0 < stats["nmse"]
    assert stats["terminal_absolute_error"] == -0.5
    after["observed"]["signal"][0] = -1
    with pytest.raises(ValueError, match="observations"):
        path._measure(rows)


def test_no_new_forecast_or_search_and_refuse_changed_results(
    request, monkeypatch, tmp_path
):
    source, root, out, _ = request.getfixturevalue("panel")
    score = path.score_matched_revisions
    monkeypatch.setattr(score.review, "audit", lambda *_: {"status": "verified"})
    score.run(source, root, out)
    matched = tmp_path / "archive"
    matched.mkdir()
    root.rename(matched / "fit")
    out.rename(matched / "scores")
    monkeypatch.setattr(
        score.study.engine, "_input", lambda *_: pytest.fail("read benchmark")
    )
    monkeypatch.setattr(
        score, "_evaluate", lambda *_: pytest.fail("recomputed forecast")
    )
    dest = tmp_path / "trace"
    with pytest.raises(ValueError, match="separate"):
        path.audit(source, matched, matched / "trace")
    summary = path.audit(source, matched, dest)
    assert summary["post_selection_only"] and not summary["causal_attribution"]
    assert path.audit(source, matched, dest) == summary
    labels = [sealed_read(dest / k / "paths.json") for k in summary["labels"]]
    assert sum(row["current_graph"] is None for row in labels) == 1
    assert sum(len(row["omitted_training"]["events"]) for row in labels) == 12
    label = sorted(summary["labels"])[0]
    receipt = matched / "scores" / label / "revision.json"
    packet = sealed_read(receipt)
    packet.pop("artifact_sha256")
    receipt.unlink()
    sealed_write(receipt, packet | {"upstream": "wrong"})
    with pytest.raises(ValueError, match="Unbound forecast"):
        path.audit(source, matched, dest)
