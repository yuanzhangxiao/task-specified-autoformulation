"""Exercise the public CLI and verify that reporting cannot amend a frozen run."""

import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.graph_release import research as r
from tests.test_graph_release_bounded import fixture
from tests.test_graph_release_construct import PROMPT, records
from tests.test_graph_release_flow_search import simulated


def save(folder, text, rows):
    (folder / "proposer_prompt.txt").write_text(text)
    (folder / "train.json").write_text(json.dumps({"name": "train", "rows": rows}))


def test_public_run_and_start_design_flags(tmp_path, capsys):
    rows = records(same=True)
    save(tmp_path, PROMPT + " u must affect y.", rows)
    root = tmp_path / "fit"
    r.main(["fit", "--public", str(tmp_path), "--root", str(root)])
    d = json.loads(capsys.readouterr().out)
    assert d["models"] and r.fit(root, tmp_path) == d
    a = r.inputs(rows[0])
    b = deepcopy(a)
    b["initial"]["y"] += 0.01
    b["inputs"]["v"][3] = 0.25
    path = tmp_path / "events.json"
    path.write_text(json.dumps([a, b]))
    dest = tmp_path / "answers.json"
    r.main(["predict", "--root", str(root), "--events", str(path), "--out", str(dest)])
    ans = r.sealed_read(dest)
    first, second = ans["design_warnings"]
    assert (
        not first["broken_signal_relations"]
        and not first["outside_measured_start_span"]
    )
    assert (
        second["broken_signal_relations"] == ["u", "v"]
        and second["outside_measured_start_span"]
    )
    assert second["outside_initial_range"] == ["y"]
    assert first["outside_signal_range"] == []
    export = r.sealed_read(root / "fit" / "export.json")
    assert ans["predictions"] == r.frozen.predict(export, [a, b])
    with pytest.raises(ValueError):
        r.predict(root, [a | {"targets": {}}])
    (root / "science" / "summary.json").write_text("{}")
    with pytest.raises(ValueError):
        r.predict(root, [a])


def test_cli_reports_a_model_for_both_numerical_recovery_routes(tmp_path):
    for name, (text, rows) in [
        ("bounded", fixture()),
        (
            "continuous",
            (
                PROMPT
                + " u must affect y. v must affect y. Error bound for y = .0001.",
                simulated(),
            ),
        ),
    ]:
        save(tmp_path, text, rows)
        d = r.fit(tmp_path / name, tmp_path)
        assert d["engine"] == name and d["models"][0]["equations"]
        assert d["models"][0]["interpolation"]


def test_no_silent_change_of_an_unknown_constraint(tmp_path):
    save(tmp_path, PROMPT + " The future is blue.", records())
    root = tmp_path / "trial"
    result = r.fit(root, tmp_path)
    assert result["action"] == "clarify_unread_instruction" and result["models"] == []
    with pytest.raises(ValueError, match="issued model"):
        r.predict(root, [r.inputs(records()[0])])


def test_gaussian_probabilities_and_one_sided_cases(tmp_path):
    from scripts.graph_release import projection_study as ps

    a, b = ps.generate(ps.CASES["unseen_in_fit"], 1)
    # generate() returns exact means on B. Realize the declared noise law.
    rng = np.random.default_rng(901)
    for row in b:
        y = row["targets"]["y"]
        y[1:] = (np.array(y[1:]) + rng.normal(0, ps.SD, len(y) - 1)).tolist()
    save(tmp_path, ps.PROMPT, a + b)
    d = r.fit(tmp_path / "decision", tmp_path)
    s = d["scientific_review"]["statements"]["y/forbidden_u"]
    assert s["status"] == "missing_model_comparison" and s["report_probability"] is None
    assert s["report_lower"] == 0 and s["report_upper"] == 1
    assert d["scientific_review"]["review"]["action"] == "review_prohibition"
    assert d["route"] == "abstain"
