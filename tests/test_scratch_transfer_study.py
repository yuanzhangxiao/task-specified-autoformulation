"""End-to-end checks of separation, offline replay and immutable service ancestry."""

import pytest

from autoformalism.research.integrated_forecast import inputs as schedule
from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p
from scripts.function_comparison import batch
from scripts.scratch_transfer import registry, study
from tests.test_discovery_llm_collect import response
from tests.test_function_revision_exchange import answer
from tests.test_function_revision_loop import extra_signal
from tests.test_scratch_transfer_registry import prepare, write_manifest


@pytest.fixture(scope="module")
def study_fixture(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("transfer")
    base, root = tmp_path / "panel", tmp_path / "run"
    item = prepare(base, signal=True)
    packet, _ = registry.public_paths(base, item)
    future = p.encode(
        {
            "packet": packet.name,
            "batch": [
                {"slot": str(i), "schedule": schedule(extra_signal(i + 8))}
                for i in range(4)
            ],
        }
    )
    import hashlib

    item["sha256"]["schedules"] = hashlib.sha256(future).hexdigest()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(registry, "original_sources", lambda: {"mock": "test"})
        mp.setattr(registry, "REPS", (0,))
        mp.setattr(
            registry,
            "ARMS",
            tuple(s for s in registry.ARMS if "." not in s or s.endswith(".s0")),
        )
        mp.setattr(collect, "post", response)
        done = registry.register(base, root, write_manifest(base, item))
        enrollment = done["enrollment"]
        part = study.screen(base, root, enrollment, None, 1, ready_only=True)
        assert part == {"new": 1, "completed": 1, "planned": 2}
        assert (
            study.screen(base, root, enrollment, None, 1, ready_only=True)["new"] == 0
        )
        assert not (root / "screen.json").exists()
        received = batch.run(root / "transfers/initial", done["initial"], True)
        with pytest.raises(ValueError, match="digest"):
            study.screen(base, root, enrollment, "d" * 64, 1)
        first = study.screen(base, root, enrollment, received, 1)
        assert first == study.screen(base, root, enrollment, received, 1)
        assert first["calls"] == 1 and first["fits"] == 2
        shapes = {"first": "T*exp(-T**2)", "second": "bad", "third": "T"}
        mp.setattr(collect, "post", lambda b: answer(b, shapes))
        service = batch.run(root / "transfers/function", first["function"], True)
        mp.setattr(collect, "post", lambda _b: pytest.fail("unexpected live attempt"))
        draft = study.finish(base, root, first["screen"], service, 1)
        assert not (root / "training/lock.json").exists()
        final = study.finish(base, root, first["screen"], service, 1, verify=True)
        assert draft | {"verified": True} == final
        assert p.sha(root / "training/lock.json") == final["raw_sha256"]
        assert not (base / "held").exists()
        yield base, root, final, item, future


def test_checked_reverse_training(study_fixture):
    base, root, final, _, _ = study_fixture
    assert final["models"] == 5
    lock = p.load(root / "training/lock.json", final["training"])
    assert set(lock["jobs"]) == {"box/algorithm", "box/s0"}
    with pytest.raises(ValueError, match="workers"):
        study.run_jobs(None, [], None, 7)
    with pytest.raises(ValueError, match="surplus"):
        study.finish(base, root, lock["screen"], None, 1)


def test_forecast_requires_training_lock_and_unchanged_schedules(study_fixture):
    from scripts.scratch_transfer import issue

    base, root, final, item, future = study_fixture
    path = base / item["schedules"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(future + b" ")
    pin = final["training"]
    with pytest.raises(ValueError, match="schedule"):
        issue.run(base, root, pin, 1)
    path.write_bytes(future)
    result = issue.run(base, root, pin, 1)
    assert result["records"] == 5 and result["lock_sha256"] is None
    assert not (root / "issued/lock.json").exists()
    again = issue.run(base, root, pin, 1, verify=True)
    lock = root / "issued/lock.json"
    assert again["lock_sha256"] == p.sha(lock)
    assert again["receipt"] == result["receipt"]
    body = p.read(lock)
    assert set(body) == {"version", "arms", "records", "manifest_sha256"}
    assert len(body["records"]) == 5 and body["manifest_sha256"] == p.sha(
        base / "manifest.json"
    )
    for row in body["records"]:
        file = lock.parent / row["path"]
        assert p.sha(file) == row["sha256"] and len(p.read(file)["responses"]) == 4
    with pytest.raises(ValueError, match="submission"):
        issue._plain(lock, body | {"version": 2})


def test_post_lock_cost_and_turn_audit(study_fixture):
    from scripts.scratch_transfer import evidence

    base, root, final, _, _ = study_fixture
    pin = final["training"]
    audit = evidence.run(base, root, pin)
    assert audit == evidence.run(base, root, pin)
    assert audit["service"]["logical"] == 5
    saved = p.load(root / "analysis/training.json", audit["evidence"])
    rows = saved["cases"]["box"]
    assert rows["successor.s0"]["source"] == "proposal"
    assert rows["successor.s0"]["proposal_starts"] > 0
    assert rows["library.s0"]["proposal_starts"] == 0
    assert rows["frozen.s0"]["draws"] == 4
    chosen = p.read(root / "fits/box/s0/successor/result.json")
    with pytest.raises(ValueError, match="parent"):
        evidence._continued(rows["algorithm"], chosen)


def test_same_evidence_independent_receipts_require_each_original_identifier():
    from scripts.formal_evaluation import identity as ids
    from scripts.scratch_transfer.issue import _matched

    first = {
        "receipt": "left",
        "result": {"theta": [1.5], "loss": 2.0},
        "source": "refit",
    }
    second = first | {"receipt": "right"}

    def answer(point):
        code = "fit-" + ids.content_hash(point)
        return {
            "selected": code,
            "served": code,
            "supported": True,
            "curve": {"fallback": False, "targets": {"y": [1, 2]}},
        }

    a, b = answer(first), answer(second)
    assert a["selected"] != b["selected"]

    def canonical(item, response):
        return _matched(item, {"q": {"design": "schedule", "forecast": response}})

    expected = canonical(first, a)
    assert canonical(second, b) == expected
    with pytest.raises(ValueError, match="identifier"):
        canonical(second, a)
    with pytest.raises(ValueError, match="identifier"):
        canonical(second, b | {"served": a["served"]})
    for change in [
        {"supported": False},
        {"curve": {"fallback": False, "targets": {"y": [1, 2.01]}}},
    ]:
        assert expected != canonical(second, b | change)
    other = second | {"result": {"theta": [1.5001], "loss": 2.0}}
    assert expected != canonical(other, answer(other))
