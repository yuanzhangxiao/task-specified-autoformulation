"""Freeze and serve every policy with the same schedule. Never pass a target."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.mechanism_scope import evaluation
from tests.test_joint_construction_deploy import fake


def synthetic(root, monkeypatch, leak=False):
    b, ask, _ = fake()
    if leak:
        ask["batch"][2]["schedule"]["targets"] = {}
    src = SimpleNamespace(root=root, original=SimpleNamespace(replay=Path("public")))
    models = {"x": (b, {"packet": "p", "parent": {"id": "x"}})}
    monkeypatch.setattr(
        evaluation, "registration", lambda *args: {"selection": "frozen"}
    )
    monkeypatch.setattr(evaluation, "decisions", lambda *args: models)
    lock = evaluation.freeze(src, "frozen")
    q = ids.write(
        root / "requests/x/questions.json", {"key": "x", "lock": lock, "request": ask}
    )
    ticket = ids.write(
        root / "requests/manifest.json", {"lock": lock, "tasks": {"x": q[ids.DIGEST]}}
    )
    return src, lock, ticket[ids.DIGEST]


def test_both_orders_and_mismatched_inputs(tmp_path, monkeypatch):
    src, lock, ticket = synthetic(tmp_path, monkeypatch)

    def forecast(path, parent, schedules):
        assert len(schedules) == 1 and "targets" not in schedules[0]
        return [schedules[0]["initial"]]

    monkeypatch.setattr(evaluation.api, "predict_public", forecast)
    monkeypatch.setattr(evaluation.serve, "answer", lambda b, item, q, p: p)
    with pytest.raises(ValueError, match="First pass"):
        evaluation.predict(src, lock, ticket, reverse=True)
    first = evaluation.predict(src, lock, ticket)
    assert evaluation.predict(src, lock, ticket, reverse=True) == first
    with pytest.raises(ValueError):
        evaluation.predict(src, lock, "wrong")
    monkeypatch.setattr(
        evaluation, "registration", lambda *args: {"selection": "other"}
    )
    with pytest.raises(ValueError, match="runtime"):
        evaluation.predict(src, lock, ticket)


def test_invalid_schedule_before_any_prediction(tmp_path, monkeypatch):
    src, lock, ticket = synthetic(tmp_path, monkeypatch, True)

    def never(*args):
        raise AssertionError("Prediction before screening")

    monkeypatch.setattr(evaluation.api, "predict_public", never)
    with pytest.raises(ValueError):
        evaluation.predict(src, lock, ticket)
    assert not (tmp_path / "predictions").exists()
