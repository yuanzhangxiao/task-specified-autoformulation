"""The checker must catch missing substitutions or changed valid predictions."""

from copy import deepcopy

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.robust_transfer import backup, deploy, issue
from tests.test_robust_transfer_deploy import fixture


def test_changed_eligible_prediction_and_lost_failure_evidence_are_errors():
    p, point, other, q, bad = fixture()
    route = backup.package(p, point, {}, "backup", [point, other], {})
    questions = {
        "packet": "demo",
        "batch": [{"slot": "a", "schedule": q}, {"slot": "b", "schedule": bad}],
    }
    answers, history = deploy.batch(p.data, "demo", route, questions)
    issue.check(p.data.brief, "demo", questions, route, answers, history)
    base, _ = deploy.batch(p.data, "demo", route | {"alternatives": []}, questions)
    issue.preserved(base, answers)
    with pytest.raises(ValueError, match="order"):
        issue.check(
            p.data.brief, "demo", questions, route, answers, history | {"b": []}
        )
    wrong = deepcopy(answers)
    wrong["a"]["forecast"]["curve"]["targets"]["position"][-1] += 1
    with pytest.raises(ValueError, match="valid"):
        issue.preserved(base, wrong)
    wrong["b"]["forecast"]["supported"] = True
    with pytest.raises(ValueError, match="order"):
        issue.check(p.data.brief, "demo", questions, route, wrong, history)


def test_frozen_receipt_copy_is_identical_and_checked(tmp_path):
    path = "job/method/forecasts.json"
    root = tmp_path / "history"
    new = tmp_path / "replay"
    ids.write(root / path, {"responses": {"0": [0.5]}})
    files = [{"path": path, "arm": "a", "sha256": ids.sha(root / path)}]
    for verify in (False, True):
        assert issue._copy(root, new, files, verify) == {"a": {"0": [0.5]}}
    with pytest.raises(ValueError, match="inherited"):
        issue._copy(root, new, [files[0] | {"sha256": "wrong"}], True)
