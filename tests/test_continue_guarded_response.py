"""Unrestricted response continuation preserves phase and event safeguards."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import pytest

from scripts import continue_guarded_response as run
from scripts import guarded_response as probe
from tests.test_guarded_response import _case


@pytest.fixture(scope="module")
def control(tmp_path_factory):
    """Freeze the pulse-model winner of a real restricted synthetic search."""
    packet, spec, parent = _case()
    root = tmp_path_factory.mktemp("probe")
    menu = probe.investigate(root, packet, spec, parent, 90)
    child = menu["proposals"][-1]["spec"]
    c, train = packet["contract"], packet["train"]
    engine = probe._engine(c, child, train, 100, 4)
    fit, replay = engine.replay({"parameters": child["formula"]["parameters"]})
    return train, {
        "task": "control",
        "status": "diagnostic_only",
        "review": {"status": "verified"},
        "contract": c,
        "data": {"key": "train"},
        "spec": child,
        "fit": fit,
        "curves": replay["curves"],
        "nmse": replay["nmse"],
    }


@pytest.fixture
def record(monkeypatch, control):
    train, entry = deepcopy(control)

    def read(task, omitted):
        assert task == "control" and omitted == []
        return "prompt", train, {"key": "train"}

    monkeypatch.setattr(run.training, "_input", read)
    monkeypatch.setattr(
        run.training.prose_reader, "incumbent", lambda *_: (None, entry["contract"])
    )
    return entry


def test_phase_limits_and_tangents(record):
    c, rows, spec = run._load(record)
    engine = probe._engine(c, spec, rows, 100, 8)
    ref = run._check(engine, record["fit"]["parameters"])
    solver = run._Preserve(engine, ref, ["train_1"], 60)
    assert not run._losses(ref, ref)
    phases = list(run._phase_limits(ref))
    assert {n for _, n, _ in phases} == {"rise", "peak", "recovery", "tail"}
    for index, (pair, name, cap) in enumerate(phases):
        bad = deepcopy(ref)
        item = bad["response_shape"]["pairs"][0]
        item["phase_errors"][name]["rmse"] = 2 * cap**0.5
        assert run._losses(ref, bad) == [f"{pair['on']}/flow/{name}"]
        item["on"] = "train_2"
        with pytest.raises(ValueError, match="identity"):
            run._losses(ref, bad)
        # A single disturbed segment must activate only that phase constraint.
        j, on, _, region, normalized = solver.blocks[index]
        errors = np.zeros((*engine.obs.shape, 2))
        errors[j, on, 0][region] = 2 * normalized**0.5
        errors[j, on, 1][region] = normalized**0.5
        expected = np.zeros((len(phases), 2))
        expected[:, 0] = 1
        expected[index] = [-3, -4]
        np.testing.assert_allclose(solver.additional_guards(errors), expected)


def test_recheck_both_grids_and_resume(tmp_path, monkeypatch, record):
    fine = 2 * record["fit"]["rk4_substeps"]
    job = (tmp_path, "pin", record, 0, 80, fine, None)
    result = run._one(job)
    assert not result["violations"] and result["terminal_matches"]
    assert result["free"] == len(record["fit"]["parameters"])
    assert 0 < result["shot"]["calls"] <= 80
    monkeypatch.setattr(run, "_attempt", lambda *_: pytest.fail("repeated solve"))
    assert run._one(job) == result
    with pytest.raises(ValueError, match="identity"):
        run._one((tmp_path, "different", *job[2:]))

    check = run._check
    original_calls = 0

    def broken(engine, params):
        nonlocal original_calls
        if engine.substeps != fine:
            original_calls += 1
            # The original-grid reference is valid, the trial replay fails.
            if original_calls == 2:
                return None
        return check(engine, params)

    monkeypatch.setattr(run, "_check", broken)
    assert run._one(job)["violations"] == ["original replay failed"]


def test_refuse_stale_or_unreviewed_receipt(record):
    for update in (
        {"data": {}},
        {"status": "complete"},
        {"review": {"status": "pending"}},
    ):
        with pytest.raises(ValueError, match="Unverified"):
            run._load(record | update)
    for update in ({"nmse": 1.0}, {"curves": []}):
        with pytest.raises(ValueError, match="replay"):
            run._load(record | update)
    record["fit"]["graph_sha256"] = "changed"
    with pytest.raises(ValueError, match="Incompatible"):
        run._load(record)


def _row(i):
    return {
        "start": i,
        "initial": {"x": i},
        "shot": {"calls": i + 1, "parameters": {"x": i + 2}},
        "terminal_matches": True,
        "training_nmse": 0.01,
        "objective": 0.02,
        "report": {},
        "violations": [],
    }


def test_distinct_terminal_agreement_required():
    first, second = _row(0), _row(1)
    assert run._summarize([first, second])["agreement"]
    for update in (
        {"initial": first["initial"]},
        {"terminal_matches": False},
        {"violations": ["peak"]},
        {"objective": 0.03},
        {"training_nmse": 0.02},
    ):
        summary = run._summarize([first, second | update])
        assert not summary["agreement"] and summary["calls"] == 3


def test_only_unsettled_candidates_retry_and_charge_both_passes(tmp_path, monkeypatch):
    source = tmp_path / "original" / "panel.json"
    root = tmp_path / "followup"
    run.sealed_write(
        source,
        {
            "candidates": {
                key: {"fit": {"rk4_substeps": 4}} for key in ("done", "retry")
            }
        },
    )
    monkeypatch.setattr(run, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(run.training, "_identity", lambda: {"fixture": 1})

    def one(job):
        path, _, _, index, _, steps, warm = job
        if path.name == "done":
            assert steps == 4 and warm is None
            return _row(index)
        if steps == 8:
            assert warm == (None if index else {"x": 2})
        return _row(index) | {"violations": ["tail"] if index else []}

    monkeypatch.setattr(run, "_one", one)
    report = run.run(source, root, 1)
    assert report["diagnostic_only"] and not (root / "model.json").exists()
    assert report["results"]["done"]["status"] == "protected_agreement"
    assert report["results"]["done"]["calls"] == 3
    assert report["results"]["retry"]["status"] == "unresolved_keep_restricted"
    assert report["results"]["retry"]["calls"] == 6
    with pytest.raises(ValueError, match="separate"):
        run.run(source, source.parent / "new", 1)
