"""Exercise role binding, archival isolation, failed edits and deterministic resume."""

from copy import deepcopy
from pathlib import Path

import pytest

from autoformalism.research.formal_task import Task
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import positions
from scripts.route_replay import (
    api,
    assemble,
    issue,
    parents,
    reference,
    register,
    routes,
    verify,
)
from tests.test_formal_task import case
from tests.test_graph_release_contrasts import _events
from tests.test_route_replay_routes import batch, example


def _package(tmp_path: Path, monkeypatch):
    # Numbering, exported file inventory, bindings and all API checks are real.
    # Only the inexpensive toy forward model replaces the fitted trajectory engine.
    task = Task.model_validate(case())
    rows = _events()
    numbered, samples, labels = positions.number(task, rows)
    text, _ = positions.encode(numbered, samples, 0)
    tag = content_hash([text, samples])
    y, u = labels
    path = tmp_path / "bundle"
    base = path / "base"
    ids.write(base / "plan.json", {})
    ids.write(base / "constraints.json", {"value": {}})
    model = ids.write(
        base / "models/naive.json",
        {
            "method": "naive",
            "equations": {},
            "domains": {y: "unspecified"},
            "measured_starts": [y],
            "layout": {
                "inputs": [u],
                "initial": [y],
                "covariates": [],
                "auxiliaries": [],
            },
        },
    )
    item = ids.write(
        base / "recommendation.json",
        {
            "order": ["naive"],
            "public": tag,
            "design": {},
            "models": {"naive": model[ids.DIGEST]},
            "reviews": {"naive": {}},
            "constraints": content_hash({}),
        },
    )
    pool = {"naive": model}
    monkeypatch.setattr(
        routes.realize, "predict", lambda _, q: [{y: list(q[0]["inputs"][u])}]
    )
    monkeypatch.setattr(routes.rollout, "_flags", lambda *_: {})
    schedules = list(map(inputs, samples))
    history, digest = batch(item, pool, schedules)
    kind, events = routes.fitting(item, pool, schedules, history, digest)
    selected = {"base": item[ids.DIGEST], "primary": None}
    data = parents.envelope(path, item, samples, events, selected, task.model_dump())
    meta = ids.write(
        path / "parent.json",
        data
        | {
            "record": model,
            "kind": kind,
            "proof": {},
            "stage": "parent",
            "training": content_hash(rows),
        },
    )
    monkeypatch.setattr(api.release, "packet", lambda _: (text, samples))
    monkeypatch.setattr(api.protected, "load", lambda *_: (selected, item, pool, {}))
    return path, meta, rows, samples


def test_public_alignment_and_forbidden_forecast_fields(tmp_path, monkeypatch):
    path, pkg, rows, samples = _package(tmp_path, monkeypatch)
    pin = pkg[ids.DIGEST]
    assert api.load_parent(path, pin) == pkg
    view = api.training(path, pin, tmp_path)
    assert view["rows"] == rows and view["targets"] == ["y"]
    public = list(map(inputs, rows))
    f = api.predict_public(path, pin, public)
    assert [q["predicted"] for q in f] == view["predicted"]
    assert [q["design"] for q in f] == list(map(content_hash, public))
    assert [q["numerical_design"] for q in f] == list(
        map(content_hash, map(inputs, samples))
    )
    assert all(not q["scientific_eligible"] for q in f)
    # No reuse of the archived predictions by position.
    q = deepcopy(public[-1])
    q["inputs"]["u"][-1] = 0.375
    assert api.predict_public(path, pin, [q])[0]["predicted"]["y"][-1] == 0.375
    with pytest.raises(ValueError):
        api.predict_public(path, pin, rows)
    with pytest.raises(ValueError):
        api.predict(path, pin, [])
    with pytest.raises(ValueError):
        api.predict(path, pin, public)
    with pytest.raises(ValueError, match="external commitment"):
        api.load_parent(path, "wrong")


def test_bad_role_binding_and_incomplete_model_fail_before_fallback(
    tmp_path, monkeypatch
):
    path, pkg, _, samples = _package(tmp_path, monkeypatch)
    pin = pkg[ids.DIGEST]
    samples[0]["targets"]["channel000001"][-1] += 1
    with pytest.raises(ValueError, match="training packet"):
        api.training(path, pin, tmp_path)
    (path / "base/models/naive.json").write_text("{}")
    with pytest.raises(ValueError, match="exported route"):
        api.load_parent(path, pin)


def test_issue_resume_reversed_and_reject_changed_schedule(tmp_path, monkeypatch):
    path, pkg, rows, _ = _package(tmp_path, monkeypatch)
    q = tmp_path / "schedules"
    requests = ids.write(q, {"schedules": list(map(inputs, rows))})
    spec = {
        "request": requests[ids.DIGEST],
        "request_indices": [3, 7],
        "fit_indices": [0, 1],
    }
    args = (path, pkg[ids.DIGEST], q, spec, tmp_path / "out", "a")
    rec = issue._job((*args, False))
    assert rec == issue._job((*args, False)) == issue._job((*args, True))
    with pytest.raises(ValueError, match="Mismatched"):
        issue._job((*args[:-1], "b", False))
    with pytest.raises(ValueError, match="Invalid schedule"):
        issue._job(
            (
                path,
                pkg[ids.DIGEST],
                q,
                spec | {"request_indices": [7, 7]},
                tmp_path / "bad",
                "a",
                False,
            )
        )


def test_protected_primary_failure_keeps_two_levels_of_provenance(monkeypatch):
    item, models, events = example(monkeypatch)
    raw = routes.original(item, models, events[-1], allowed=False)
    data = raw | {"review": item["reviews"]["last"], "failure": "resolution"}
    monkeypatch.setattr(routes.protected, "one", lambda *_: data)
    choice = {"primary": {"choice": "edit"}}
    bundle = choice, item, models, {}
    out = routes.revised(bundle, events[-1], allowed=True)
    assert out["failure"] == "resolution" and "ode" in out["failures"]
    assert out["fallback"] and not out["scientific_eligible"]
    reference.same_decision(out, data)
    with pytest.raises(ValueError, match="actual path"):
        reference.same_decision(out, data | {"method": "ode"})
    with pytest.raises(ValueError, match="shared equation"):
        routes.revised(bundle, events[-1], allowed=False)
    data["model"] = "incorrect"
    with pytest.raises(ValueError, match="fallback"):
        routes.revised(bundle, events[-1], allowed=True)


def test_numerical_recovery_requires_exact_earlier_failure(tmp_path, monkeypatch):
    path, meta, rows, samples = _package(tmp_path, monkeypatch)
    q = inputs(rows[1])
    e = inputs(samples[1])
    (out,) = api.predict_public(path, meta[ids.DIGEST], [q])
    record = meta | {
        "historical_failure": {"exception": "earlier issue"},
        "historical_model": None,
    }
    prior = {"design": content_hash(e), "failed": "earlier issue"}
    task = Task.model_validate(case())
    assert verify._check(record, task, out, q, e, prior) == "recovered"
    with pytest.raises(ValueError, match="Unexplained"):
        verify._check(record, task, out, q, e, prior | {"failed": "later issue"})
    with pytest.raises(ValueError, match="eligibility"):
        verify._check(record, task, out | {"scientific_eligible": True}, q, e, prior)


def test_registration_is_separate_and_pinned(tmp_path):
    src = tmp_path / "inputs"
    out = tmp_path / "pin.json"
    pin = ids.write(src / "fit_status.json", {"tasks": {"abc": {"fit": "x"}}})[
        ids.DIGEST
    ]
    paths = src / "tasks/abc"
    target = paths / "public/packet"
    target.mkdir(parents=True)
    (target / "proposer_prompt.txt").write_text("toy")
    ids.write(
        paths / "fit/run/construction/portable/manifest.json", {"training_only": True}
    )
    result = register.register(src, pin, out)
    assert result == register.register(src, pin, out)
    with pytest.raises(ValueError, match="read-only"):
        register.register(src, pin, src / "unexpected.json")
    with pytest.raises(ValueError, match="commitment"):
        register.register(src, "changed", out)
    (target / "proposer_prompt.txt").write_text("other")
    with pytest.raises(ValueError):
        register.register(src, pin, out)


def test_new_snapshot_rejects_ambiguous_packet_and_wrong_role(tmp_path, monkeypatch):
    src, dest = tmp_path / "source", tmp_path / "target"
    task = Task.model_validate(case())
    numbered, values, _ = positions.number(task, _events())
    text, rows = positions.encode(numbered, values, 0)
    monkeypatch.setattr(assemble.release, "packet", lambda _: (text, rows))
    spec = {"public": content_hash([text, rows]), "forecasts": len(rows)}
    roster = {"a": spec, "b": spec | {"lookalike": True}}
    archive = ids.write(
        src / "portable/manifest.json", {"training_only": True, "tasks": roster}
    )
    args = src, archive[ids.DIGEST], tmp_path / "training", task
    with pytest.raises(ValueError, match="ambiguous"):
        assemble.export(*args, dest)
    with pytest.raises(ValueError, match="separate"):
        assemble.export(*args, src)
    second = tmp_path / "fresh"
    lock = ids.write(
        second / "portable/manifest.json", {"training_only": True, "tasks": {"c": spec}}
    )
    with pytest.raises(ValueError, match="declaration"):
        assemble.export(
            second, lock[ids.DIGEST], args[2], Task.model_validate(case("path")), dest
        )
