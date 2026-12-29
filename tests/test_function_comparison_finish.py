"""Exact reuse of replies, objective checkpoints and a closed prediction interface."""

import pytest

from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p
from scripts.function_comparison import batch, finish, screening
from tests.test_function_revision_exchange import answer
from tests.test_function_revision_policy import prepared, signal


def schedule():
    row = signal(8, lambda x: x**5)
    q = {k: row[k] for k in ("time", "inputs", "auxiliaries", "covariates")}
    q["initial"] = {"position": 0.8}
    return {"packet": "preview", "batch": [{"slot": "future", "schedule": q}]}


def test_equal_budgets_and_identical_invited_branches(tmp_path, monkeypatch):
    problem, winner = prepared(lambda x: x**5)
    a = screening.Ancestor(problem, winner, {"covered": True}, "u" * 64, "preview")
    home = tmp_path / "cases" / "sample"
    transfer = tmp_path / "transfer"
    first = screening.prepare(a, home, broaden=True)
    prefix, detail = first.seal(transfer)
    plan = screening.bundle(tmp_path, {"sample": prefix})
    counter = []

    def reply(body):
        counter.append(body["model"])
        return answer(body, {"first": "T**5", "second": "bad", "third": "sin(T)"})

    monkeypatch.setattr(collect, "post", reply)
    batch.run(transfer, plan["bundle"], live=True)
    assert len(counter) == 9
    result = finish.compete(first, transfer, prefix)
    checked = screening.prepare(a, home, broaden=True, verify=True)
    assert finish.compete(checked, transfer, prefix, reversed_order=True) == result
    forecast = finish.issue(a, home, result, schedule(), tmp_path / "forecasts")
    assert len(forecast) == 21
    assert (
        finish.issue(a, home, result, schedule(), tmp_path / "forecasts", verify=True)
        == forecast
    )
    for name in detail["jobs"]:
        assert forecast["standard." + name] == forecast["expanded." + name]
    with pytest.raises(ValueError):
        finish.issue(a, home, result, schedule() | {"targets": {}}, tmp_path / "other")
    j = next(iter(detail["jobs"].values()))
    (transfer / "cache" / j / "timing.json").write_text("{}")
    with pytest.raises(ValueError):
        finish.compete(checked, transfer, prefix)


def test_hosted_uninvited_parent_only_uses_own_profile(tmp_path):
    problem, winner = prepared(lambda x: x * 0)
    base = {"covered": True, "language": {"profile": p.profile("gpt-oss-120b", 1)}}
    a = screening.Ancestor(problem, winner, base, "tag", "preview")
    home = tmp_path / "case"
    first = screening.prepare(a, home, broaden=False)
    prefix, doc = first.seal(tmp_path / "noop")
    assert not doc["jobs"]
    seal = finish.compete(first, tmp_path / "noop", prefix)
    out = finish.read_choices(home, seal)
    assert set(out) == {"ancestor", "library", "standard.gpt-oss-120b.s1"}
    assert out["library"] == out["standard.gpt-oss-120b.s1"]
    with pytest.raises(ValueError):
        finish.read_choices(home, "wrong")
