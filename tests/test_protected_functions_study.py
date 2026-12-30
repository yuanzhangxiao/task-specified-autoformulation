"""Train, close the source lock and check a malformed replay on invented data."""

import pytest

from scripts.discovery_llm import protocol as p
from scripts.protected_functions import arms, enrollment, study
from tests.test_scratch_transfer_study import study_fixture as study_fixture


@pytest.fixture(scope="module")
def protected_fixture(request):
    base, reference, ready, item, future = request.getfixturevalue("study_fixture")
    root = reference.parent / "extension"
    cfg = base, reference, root
    trained = ready["training"]
    plan = enrollment.prepare(*cfg, trained, 1)
    assert plan["extra"] == 0 and plan["reused"] == 1
    assert plan == enrollment.prepare(*cfg, trained, 1, verify=True)
    opts = (*cfg, plan["prepared"], 1)
    assert study.finish(*opts, ready_only=True)["new"] == 1
    assert study.finish(*opts, ready_only=True)["new"] == 0
    assert not (root / "training/lock.json").exists()
    with pytest.raises(ValueError, match="partial"):
        study.finish(*opts, ready_only=True, verify=True)
    draft = study.finish(*opts)
    assert not (root / "training/lock.json").exists()
    final = study.finish(*opts, verify=True)
    assert draft | {"verified": True} == final
    assert not (base / "held").exists()
    return (*cfg, final, item, future)


def test_empirical_training_lock_matches_attempts(protected_fixture):
    _, _, root, final, _, _ = protected_fixture
    lock = p.load(root / "training/lock.json", final["training"])
    assert final["models"] == 11 and len(lock["arms"]) == 11
    j = lock["jobs"]["box/s0"]
    v = p.load(root / "fits/box/s0/result.json", j["extension"]["result"])
    assert len(v["decisions"]) == 6
    for k, d in v["decisions"].items():
        entry = p.load(
            root / "fits/box/s0/models" / f"{k}.json", j["models"][k + ".s0"]
        )
        assert d["selected"] == entry["selected"]
        assert d["extra"]["starts"] <= 3 and d["extra"]["calls"] <= 324
        if d["changed"]:
            assert d["selected"]["admissible"]
    assert v["decisions"]["protected"] == v["decisions"]["wide_llm"]
    assert v["decisions"]["reserve"] == v["decisions"]["wide_library"]
    assert v["response"]["draws"][0]["status"] == "parsed"


def test_routing_happens_prior_to_extra_starts():
    g = arms.groups({"scope": "broader", "diagnostic": "missing_route"})
    assert g == {
        "reserve": None,
        "protected": None,
        "wide_library": "library",
        "wide_llm": "language",
        "restart": "restart",
        "routed": "graph",
    }
    with pytest.raises(ValueError, match="ordinary"):
        arms.groups({"scope": "ordinary", "diagnostic": "restart"})
    assert len(arms.ARMS) == 29


def test_unqualified_replacement_and_repeated_nominations_are_ineligible():
    winner = {"result": {"loss": 2}, "review": {"grade": "supported"}}
    v = {
        "slot": "test",
        "result": {"loss": 1},
        "admissible": True,
        "receipt": "pin",
        "review": {"grade": "conflict"},
    }
    with pytest.raises(ArithmeticError, match="supported"):
        arms._arm(winner, True, [v], None)
    with pytest.raises(ValueError, match="Repeated"):
        arms._arm(winner, True, [v, v], None)


def test_both_forecast_rosters_and_unchanged_model_replay(protected_fixture):
    from scripts.protected_functions import issue
    from scripts.scratch_transfer import issue as original

    panel, reference, root, final, item, future = protected_fixture
    file = panel / item["schedules"]
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(future + b" ")
    pin = final["training"]
    with pytest.raises(ValueError, match="schedule"):
        issue.run(panel, reference, root, pin, 1)
    file.write_bytes(future)
    base = p.load(root / "training/lock.json", pin)["base"]
    original.run(panel, reference, base, 1)
    previous = original.run(panel, reference, base, 1, verify=True)["lock_sha256"]
    draft = issue.run(panel, reference, root, pin, 1, previous_issue=previous)
    assert draft["records"] == 11 and not (root / "issued/lock.json").exists()
    complete = issue.run(
        panel, reference, root, pin, 1, verify=True, previous_issue=previous
    )
    assert complete["receipt"] == draft["receipt"]
    target = root / "issued/lock.json"
    assert p.sha(target) == complete["lock_sha256"]
    with pytest.raises(ValueError, match="previous submission"):
        issue._same_reference(reference, "0" * 64, p.read(target))
    with pytest.raises(ValueError, match="Different forecasts"):
        issue._same_reference(reference, previous, p.read(target) | {"records": []})


def test_counts_bind_physical_and_logical_cost(protected_fixture):
    from scripts.formal_evaluation import identity as ids
    from scripts.protected_functions import evidence

    panel, ref, root, lock, _, _ = protected_fixture
    resp = evidence.run(panel, ref, root, lock["training"])
    assert resp["models"] == 11
    record = ids.read(root / "analysis/training.json", resp["evidence"])
    assert resp["requests"] == 5 and record["service"]["physical"] == 5
    assert record["collector"]["extra"]["requests"] == 0
    assert (
        record["costs"]["reserve"]["starts"] == record["costs"]["protected"]["starts"]
    )
    assert record["costs"]["protected"]["language_calls"] == 1
    assert record["costs"]["reserve"]["language_calls"] == 0
    assert record["diagnostics"]["box/s0"]["scope"] == "ordinary"
    with pytest.raises(ValueError, match="library selection"):
        evidence._support({"result": {"loss": 0}}, {"result": {"loss": 0.1}})


def test_individual_protocol_matches_the_corresponding_paired_fit(
    protected_fixture, tmp_path
):
    from pathlib import Path

    from scripts.discovery_llm import collect
    from scripts.formal_evaluation import identity as ids
    from scripts.protected_functions import single
    from scripts.scratch_transfer import registry
    from tests.test_function_revision_exchange import answer

    panel, ref, root, final, item, future = protected_fixture
    packet, request = registry.public_paths(panel, item)
    home = ref / "fits/box/s0"
    dest = tmp_path / "one"
    lock = p.load(root / "training/lock.json", final["training"])
    models = lock["jobs"]["box/s0"]["models"]
    args = (
        packet,
        request,
        home / "frozen",
        home / "library",
        models["library.s0"],
        dest,
    )
    opened = single.continue_fit(*args)
    assert opened["status"] == "awaiting_responses" and opened["stage"] == "function"
    assert opened == single.continue_fit(*args)
    assert not (dest / "result.json").exists()
    payload = {"first": "T*exp(-T**2)", "second": "bad", "third": "T"}
    response = collect.collect(
        Path(opened["plan"]),
        opened["plan_sha256"],
        tmp_path / "fake",
        send=lambda body: answer(body, payload),
    )
    reply = (Path(response["path"]), response[p.SEAL])
    done = single.continue_fit(*args, reply=reply)
    assert done == single.continue_fit(*args, verify=True)
    assert done["extra"]["starts"] <= 3
    expected = p.load(
        root / "fits/box/s0/models/protected.json", models["protected.s0"]
    )
    actual = ids.read(dest / "result.json", done[p.SEAL])
    assert actual["selected"]["result"] == expected["selected"]["result"]
    assert actual["selected"]["addition"] == expected["selected"]["addition"]
    with pytest.raises(ValueError, match="saved reply"):
        single.continue_fit(*args, reply=reply)
    with pytest.raises(ValueError, match="directory"):
        single.continue_fit(*args[:-1], home / "library/sub")
    issued = single.predict(packet, dest, done[p.SEAL], p.decode(future))
    assert issued == single.predict(
        packet, dest, done[p.SEAL], p.decode(future), reverse=True
    )
    with pytest.raises(ValueError):
        single.predict(packet, dest, done[p.SEAL], p.decode(future) | {"truth": {}})


def test_explanation_recovers_the_actual_interventions(protected_fixture):
    from collections import Counter
    from types import SimpleNamespace

    from scripts.formal_evaluation import identity as ids
    from scripts.independent_verifier import training
    from scripts.protected_functions import evidence, review
    from scripts.scratch_transfer import registry, statistics

    panel, ref, root, lock, item, _ = protected_fixture
    pin = evidence.run(panel, ref, root, lock["training"])["evidence"]
    record = ids.read(root / "analysis/training.json", pin)
    decision = p.load(root / "training/lock.json", lock["training"])
    t = training.receive(registry.public_paths(panel, item)[0])
    truth = {"box": {"training_variance": statistics.variance(t.rows)}}
    scores = {"box": {k: {"nmse": 1.0} for k in record["cases"]["box"]}}
    st = SimpleNamespace(
        panel=panel,
        base=ref,
        root=root,
        scores={"cases": scores},
        train=record,
        decision=decision,
        truth=truth,
    )
    readout, expressions = review._readout(st, "box", 0, t, t.rows)
    assert set(expressions) == set(arms.ADDITIONAL)
    assert readout["scope"] == "ordinary"
    first = {
        "id": "box",
        "family": "toy",
        "diagnostics": {"s0": readout},
        "fits": record["cases"]["box"],
        "scores": scores["box"],
    }
    totals = review.cohorts([first])
    assert totals["broader"]["systems"] == 0
    assert totals["ordinary"]["fits"] == 1
    assert (
        totals["all"]["language_starts"]
        == record["costs"]["protected"]["proposal_starts"]
    )
    assert Counter(totals["all"]["vs_control"]["counts"]) == {"tie": 1}
    assert review.summary_table(first)["protected"] == 1.0
    assert len(review.diagnostic_table(first)) == 1
