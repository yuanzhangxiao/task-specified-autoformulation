"""Lock the report independently of the estimator and preserve missing cases."""

import json

import pytest

from scripts.graph_release import projection_study as ps
from scripts.graph_release import report_transfer as rep
from tests.registered_transfer import registered


def test_missing_not_confirmed():
    d = {"export": "same", "status": "unresolved", "challenge": False}
    e = {"export": "same", "assessment": "unresolved"}
    r = rep.augment(d, e)
    assert (
        r["guarded_probability"] is None
        and r["guarded_upper"] - r["guarded_lower"] == 1.0
    )
    with pytest.raises(ValueError):
        rep.augment(d, e | {"export": "different"})


def test_blind_submission_does_not_compare_systems(tmp_path):
    x, y = ps.generate(ps.CASES["strong"], 0)
    d = tmp_path / "public" / "aq"
    d.mkdir(parents=True)
    p = d / "proposer_prompt.txt"
    t = d / "train.json"
    p.write_text(ps.PROMPT)
    t.write_text(json.dumps({"name": "train", "rows": x + y}))
    path = tmp_path / "protocol.json"
    case = {
        "rule": "gaussian",
        "claim": "y/forbidden_u",
        "prompt_sha256": rep.blind.digest(p),
        "train_sha256": rep.blind.digest(t),
    }
    path.write_text(json.dumps({"status": "training_only", "cases": {"aq": case}}))
    h = rep.blind.digest(path)
    root = tmp_path / "results"
    r = registered(rep, root, tmp_path, h)
    assert registered(rep, root, tmp_path, h) == r
    rows = json.loads((root / "statements.json").read_text())
    raw = json.loads((root / "raw" / "statements.json").read_text())
    assert all(rows["aq"][k] == v for k, v in raw["aq"].items())
    assert rows["aq"]["guard_status"] in {
        "conditional_comparison",
        "missing_model_comparison",
    }
    (root / "statements.json").write_text("{}")
    registered(rep, root, tmp_path, h, error="Changed report")
