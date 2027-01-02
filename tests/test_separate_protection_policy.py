import pytest

from scripts.discovery_llm import protocol as p
from scripts.graph_release import locks
from scripts.information_revision import resolution
from scripts.robust_transfer import backup
from scripts.separate_protection import policy
from tests.test_graph_completion_numeric import artificial
from tests.test_separate_protection_admission import known, route


def test_three_starts_six_policies_and_checked_resume(tmp_path):
    problem, before, _ = known()
    routes, a = policy.apply(problem, before, tmp_path, "test")
    assert a["invited"] and len(routes) == 6
    assert routes["prior"] == before
    assert len(a["attempts"]) == 3
    assert len(list(tmp_path.glob("*.json"))) == 3
    assert set(a["attempts"]) == set(policy.search.SEARCHES)
    for arm, (run, split) in policy.OPTIONS.items():
        rec = a["attempts"][run]
        assert 0 < rec["work"]["calls"] <= 108
        assert rec["work"]["audits"] == len(rec["endpoints"]) <= 2
        candidate = policy.admission.choose(rec["endpoints"], separate=split)
        if candidate is not None:
            assert routes[arm]["selected"] == candidate
            assert a["winners"][arm] == candidate["slot"]
            assert candidate["result"]["loss"] < before["selected"]["result"]["loss"]
        else:
            assert before == routes[arm]
    assert any(a["winners"].values())
    assert (routes, a) == policy.apply(problem, before, tmp_path, "test", verify=True)
    key = a["attempts"]["joint"]["plan"]
    fn = tmp_path / (key + ".json")
    fn.write_bytes(fn.read_bytes().replace(b'"calls": ', b'"calls": 10', 1))
    with pytest.raises(ValueError):
        policy.apply(problem, before, tmp_path, "test", verify=True)


def test_abstention_preserves_every_service(tmp_path):
    problem, _, point = artificial()
    before = route(problem, point)
    choices, a = policy.apply(problem, before, tmp_path, "irrelevant")
    assert not a["invited"] and a["status"] == "needs_graph_completion"
    assert all(x == before for x in choices.values()) and not list(tmp_path.iterdir())
    problem, before, exact = known()
    result = resolution.at(problem.data, exact, 1)
    record = before["selected"] | {
        "result": result,
        "review": resolution.review(problem, exact, result),
    }
    service = route(problem, record)
    choices, a = policy.apply(problem, service, tmp_path, "irrelevant")
    assert a["status"] == "already_accurate"
    assert not list(tmp_path.iterdir())
    assert p.digest(service) == a["original"]
    assert all(
        backup.name(h["selected"]) == service["primary"] for h in choices.values()
    )
    assert locks.plain(a) == a
