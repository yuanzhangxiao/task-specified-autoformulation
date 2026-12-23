"""The custodian, numerical worker and scorer have different information."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from autoformalism.research.formal_task import Task
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import (
    diagnostics,
    freeze,
    identity,
    issue,
    requests,
    score,
)
from scripts.formal_evaluation.__main__ import _parser
from scripts.formal_tasks import forecast, observed
from tests.test_formal_task import case
from tests.test_graph_release_contrasts import _events

REVIEW = {"paths": "represented", "scientific_conclusion": "unresolved"}


def _sealed(data):
    return data | {identity.DIGEST: content_hash(data)}


def _study():
    task = Task.model_validate(case())
    raw = _events()
    binding = forecast.binding(task, "opaque", "selected")
    method = _sealed(
        {
            "tasks": {
                "example": {
                    "binding": binding,
                    "training": content_hash(raw),
                    "training_designs": content_hash([inputs(q) for q in raw]),
                    "routes": [
                        {
                            "model": "stored",
                            "method": None,
                            "choice": None,
                            "graph": content_hash(REVIEW),
                        },
                        {
                            "model": "persist",
                            "method": "persistence",
                            "choice": None,
                            "graph": content_hash(REVIEW),
                        },
                    ],
                    "scales": {"y": 2.0},
                    "panel": "group",
                    "scientific_conclusion": "unresolved",
                    "paths": "represented",
                }
            }
        }
    )
    return method, raw


def _input():
    method, rows = _study()
    public, private = requests.separate(method, "train", {"example": rows})
    return method, rows, _sealed(public), _sealed(private)


def _issued(method, public):
    # Deliberately use persistence, entirely blind to post-start outcomes.
    records = {}
    for tag, events in requests.schedules(method, public).items():
        records[tag] = [
            {
                "design": content_hash(ev),
                "model": "persist",
                "method": "persistence",
                "fallback": True,
                "review": REVIEW,
                "predicted": {
                    k: [v] * len(ev["time"]) for k, v in ev["initial"].items()
                },
            }
            for ev in events
        ]
    return _sealed(
        {
            "method": method[identity.DIGEST],
            "request": public[identity.DIGEST],
            "predictions": records,
        }
    )


def test_later_outcomes_are_blind_and_at_same_start_private_only():
    method, rows = _study()
    # Only synthetic arrays. No file containing an actual evaluation split.
    rows[0]["trajectory_id"] = "event-a"
    a, key_a = requests.separate(method, "val", {"example": rows})
    rows[0]["targets"]["y"][2] += 555.0
    b, key_b = requests.separate(method, "val", {"example": rows})
    assert a == b and key_a != key_b
    assert "event-a" not in json.dumps(a)
    assert all(set(r.keys()) == {"schedule", "slot"} for r in a["batch"]["opaque"])
    first = _issued(method, _sealed(a))
    assert first == _issued(method, _sealed(b))
    rows[0]["targets"]["y"][0] += 5
    c, key_c = requests.separate(method, "val", {"example": rows})
    assert c != a
    key_c["request"] = content_hash(a)
    with pytest.raises(ValueError):
        score._restore(method, _sealed(a), _sealed(key_c))
    with pytest.raises(ValueError, match="Changed training"):
        requests.separate(method, "train", {"example": rows})


@pytest.mark.parametrize("field", ["targets", "observations", "label", "truth"])
def test_forbid_future_fields_even_with_updated_public_hash(field):
    method, _, req, _ = _input()
    event = req["batch"]["opaque"][0]
    event["schedule"][field] = [12.0]
    event["slot"] = requests._key("opaque", 0, event["schedule"])
    with pytest.raises(ValueError, match="input-only"):
        requests.schedules(method, req)


def test_identical_schedules_distinct_slots_and_event_roster():
    method, raw = _study()
    rows = [raw[0], raw[0] | {"trajectory_id": "again"}]
    batch, _ = requests.separate(method, "val", {"example": rows})
    one, two = batch["batch"]["opaque"]
    assert one["schedule"] == two["schedule"] and one["slot"] != two["slot"]
    batch["batch"]["opaque"].reverse()
    with pytest.raises(ValueError, match="reordered"):
        requests.schedules(method, _sealed(batch))
    for data in (
        {},
        {"example": []},
        {"example": [raw[0], raw[0]]},
        {"extra": rows, "example": rows},
    ):
        with pytest.raises(ValueError):
            requests.separate(method, "val", data)


def test_bad_key_binds_start_event_order_and_number():
    method, rows, public, private = _input()
    assert score._restore(method, public, private) == {"example": rows}
    for bad in ("swapped", "duplicate", "short", "start"):
        changed = deepcopy(private)
        source = changed["answers"]["opaque"]
        if bad == "swapped":
            source.reverse()
        if bad == "duplicate":
            source[1]["event"] = source[0]["event"]
        if bad == "short":
            source[0]["targets"]["y"].pop()
        if bad == "start":
            source[0]["targets"]["y"][0] += 1
        with pytest.raises(ValueError):
            score._restore(method, public, changed)


def test_must_bind_the_specific_model_and_fallback():
    method, _, req, _ = _input()
    for k, change in (("model", "injected"), ("review", {}), ("fallback", False)):
        issued = _issued(method, req)
        issue.validate(method, req, issued)
        issued["predictions"]["opaque"][0][k] = change
        with pytest.raises(ValueError, match="fallback order"):
            issue.validate(method, req, issued)
    req["batch"]["opaque"].pop()
    with pytest.raises(ValueError, match="training schedules"):
        requests.schedules(method, req)


@pytest.mark.parametrize(
    "change", ["drop", "wrong_task", "different", "empty", "bad_number"]
)
def test_malformed_predictions_die_before_answer_access(monkeypatch, tmp_path, change):
    method, _, req, _ = _input()
    issued = _issued(method, req)
    records = issued["predictions"]["opaque"]
    if change == "drop":
        records.pop()
    elif change == "wrong_task":
        issued["predictions"].clear()
    elif change == "different":
        records.reverse()
    elif change == "empty":
        records[0]["predicted"] = {}
    else:
        k = next(iter(records[0]["predicted"]))
        records[0]["predicted"][k][0] = True
    monkeypatch.setattr(freeze, "load", lambda *args: method)

    def read(path, _):
        if path.name == "outcomes":
            pytest.fail("Open key only after a complete valid batch")
        return req if path.name == "public" else issued

    monkeypatch.setattr(identity, "read", read)
    with pytest.raises(ValueError):
        score.evaluate(
            tmp_path / "model",
            "m",
            tmp_path / "public",
            "r",
            tmp_path / "issued",
            "p",
            tmp_path / "outcomes",
            "o",
            tmp_path / "scores",
        )


def test_seal_rejects_tampering_duplicate_keys_and_alternate_rehash(tmp_path):
    path = tmp_path / "x.json"
    saved = identity.write(path, {"x": 1})
    assert identity.write(path, {"x": 1}) == saved
    with pytest.raises(ValueError, match="external"):
        identity.write(path, {"x": 2})
    for text in ['{"x":2,"x":1}', '{"x": NaN}', json.dumps(_sealed({"x": 2}))]:
        path.write_text(text)
        with pytest.raises(ValueError):
            identity.read(path, saved[identity.DIGEST])


def test_post_start_error_keeps_fallback_and_constant_scale_and_failure():
    method, rows, req, _ = _input()
    item = method["tasks"]["example"]
    prediction = _issued(method, req)["predictions"]["opaque"]
    scored = score.task(item, rows, prediction)
    assert scored["summary"]["mean"] == pytest.approx(29 / 24)
    assert scored["fallbacks"] == 2
    assert scored["events"][1]["rmse"]["y"] == pytest.approx((29 / 3) ** 0.5)
    partial = score.task(item, rows, [prediction[0], {"failed": "integration"}])
    zero = score.task(item | {"scales": {"y": 0.0}}, rows, prediction)
    assert zero["events"][1]["rmse"] == scored["events"][1]["rmse"]
    assert partial["summary"]["failed"] == 1 and zero["summary"]["scored"] == 0
    result = score.aggregate({"one": scored, "two": partial, "three": zero})
    assert result["mean"] is None and result["panel_mean"] is None
    assert result["event_summary"]["events"] == 6
    assert result["sources"] == {"persistence": 5, "failed": 1}
    assert result["diagnostics"] is None


def test_targets_then_events_then_variants_and_panel_sensitivity():
    method, rows, req, _ = _input()
    data = _issued(method, req)["predictions"]["opaque"]
    item = method["tasks"]["example"]
    rep = score.task(item, rows, data)
    # Unequal trajectory counts and unequal numbers of variants per panel.
    other = score.task(item | {"panel": "other"}, rows[:1], data[:1])
    out = score.aggregate({"one": rep, "two": rep, "three": other})
    assert out["mean"] == pytest.approx(29 / 36)
    assert out["panel_mean"] == pytest.approx(29 / 48)
    assert out["event_summary"]["mean"] == pytest.approx(29 / 30)


def test_equal_diagnostics_on_training_and_names_unrelated_to_split():
    rows = _events()
    curves = [r["targets"] for r in rows]
    scales = {"y": 2.0}
    legacy = observed.stats(rows, curves, scales)
    check = diagnostics.measure(rows, curves, scales, ["y"])
    assert check["shapes"] == legacy["shapes"]
    assert check["contrasts"]["pairs"] == legacy["contrasts"]["pairs"]
    for i, row in enumerate(rows):
        row["trajectory_id"] = f"run-{i}"
        row["auxiliaries"] = {"aux": [0, i, 0, 0]}
    new = diagnostics.measure(rows, curves, scales, ["y"])
    (pair,) = new["contrasts"]["pairs"]
    assert pair["changed_auxiliaries"] == ["aux"]
    assert pair["on"] == "run-1" and pair["adequate"]
    rows[0]["targets"]["y"][0] = 3
    assert not diagnostics.measure(rows, curves, scales, ["y"])["contrasts"]["pairs"]


def test_cli_separates_worker_and_scorer():
    options = [
        "issue",
        "--method",
        "a",
        "--expect-method",
        "b",
        "--requests",
        "c",
        "--expect-requests",
        "d",
        "--out",
        "e",
    ]
    assert not hasattr(_parser().parse_args(options), "outcomes")
    with pytest.raises(SystemExit):
        _parser().parse_args([*options, "--outcomes", "private"])
    assert freeze.ids.rules()["primary"]["extra_feature_passes"] == 0


def test_interrupted_issue_and_scoring_resume_without_refit(tmp_path, monkeypatch):
    method, _, req, outcomes = _input()
    source, dest = tmp_path / "requests.json", tmp_path / "forecast"
    source.write_text(json.dumps(req))
    tag = "opaque"
    method["manifest"] = {}
    monkeypatch.setattr(freeze, "load", lambda *args: method)
    monkeypatch.setattr(issue.detached, "unpack", lambda *args: None)
    target = next(iter(requests.schedules(method, req)[tag][0]["initial"]))
    model = (
        None,
        {"public": tag, "order": ["original"]},
        {"original": {"domains": {target: "nonnegative"}}},
        {},
    )
    monkeypatch.setattr(issue.predict, "load", lambda *args: model)
    calls = []

    def predict(*args):
        row = args[-1]
        assert set(row) == {"time", "inputs", "auxiliaries", "initial", "covariates"}
        assert "train_" not in json.dumps(row)
        calls.append(content_hash(row))
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return {
            "design": calls[-1],
            "model": "stored",
            "fallback": False,
            "review": REVIEW,
            "predicted": {target: [0] * len(row["time"])},
        }

    monkeypatch.setattr(issue.predict, "one", predict)
    inputs = (
        tmp_path / "models",
        method[identity.DIGEST],
        source,
        req[identity.DIGEST],
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        issue.issue(*inputs, dest)
    assert not (dest / "predictions.json").exists()
    result = issue.issue(*inputs, dest)
    assert len(calls) == 3 and calls[1] == calls[2]
    assert issue.issue(*inputs, dest) == result and len(calls) == 3
    key = tmp_path / "private.json"
    key.write_text(json.dumps(outcomes))
    scoring = (
        *inputs,
        dest / "predictions.json",
        result[identity.DIGEST],
        key,
        outcomes[identity.DIGEST],
        tmp_path / "measured",
    )
    scored = score.evaluate(*scoring)
    assert scored["event_summary"]["scored"] == 2
    assert scored["diagnostics"]["complete"][1] > 0
    assert score.evaluate(*scoring) == scored and len(calls) == 3
    updated = deepcopy(outcomes)
    updated["answers"][tag][0]["targets"]["y"][-1] = 3
    key.write_text(json.dumps(updated))
    with pytest.raises(ValueError, match="external"):
        score.evaluate(*scoring)


def test_numerical_failure_accounted_and_configuration_error_not_hidden(monkeypatch):
    def fail(*_):
        raise ArithmeticError("invalid integration")

    monkeypatch.setattr(issue.predict, "one", fail)
    assert issue._compute((), {}) == {
        "design": content_hash({}),
        "failed": "ArithmeticError",
    }

    def wrong(*_):
        raise ValueError("bad model")

    monkeypatch.setattr(issue.predict, "one", wrong)
    with pytest.raises(ValueError, match="bad model"):
        issue._compute((), {})


def test_code_and_archive_must_match_the_registered_identity(tmp_path, monkeypatch):
    models = tmp_path / "MODELS.zip"
    models.write_bytes(b"abc")
    current = {"engine": "v1"}
    monkeypatch.setattr(identity, "runtime", lambda _: current)
    saved = identity.write(
        tmp_path / "method.json",
        {
            "protocol": identity.FORMAT,
            "files": [],
            "models": identity.sha(models),
            "runtime": current,
            "rules": identity.rules(),
        },
    )
    digest = saved[identity.DIGEST]
    assert freeze.load(tmp_path, digest) == saved
    current["engine"] = "v2"
    with pytest.raises(ValueError, match="runtime"):
        freeze.load(tmp_path, digest)
    current["engine"] = "v1"
    models.write_bytes(b"changed")
    with pytest.raises(ValueError, match="archive"):
        freeze.load(tmp_path, digest)


def test_bad_effort_cannot_be_registered():
    settings = identity.rules()["primary"]
    effort = {
        k: {"attempts": 1, "calls": 36, "audits": 3, "slots": 1}
        for k in settings["revision_slots"]
    }
    sample = {"tasks": {"any": {"effort": effort}}}
    freeze._budget(sample, settings)
    effort["expand"]["calls"] += 1
    with pytest.raises(ValueError, match="cost"):
        freeze._budget(sample, settings)
