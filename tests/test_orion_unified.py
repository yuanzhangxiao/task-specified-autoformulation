"""Round-trip and rejection checks on independent, synthetic training fixtures."""

import json
import math

import pytest

from autoformalism.staged_topology import content_hash
from scripts.orion_unified import api, audit


def _seal(**values):
    data = {"public": "synthetic", "training_only": True, **values}
    return dict(data, artifact_sha256=content_hash(data))


def _bundle(name="saved_fit", gain=0.0):
    spec = {
        "graph": {
            "variable_types": {"level": "differential", "meter": "algebraic"},
            "sources": {"level": ["level", "forcing", "speed"], "meter": ["level"]},
            "initializers": {"level": {"mode": "observed_initial", "channel": "level"}},
        },
        "formula": {
            "equations": {"level": "gain*forcing-speed*level", "meter": "2*level"},
            "initializers": {},
            "parameters": {"gain": 0.8},
        },
    }
    model = {
        "spec": spec,
        "steps": 2,
        "scales": {"level": 1.0, "meter": 2.0},
        "parameters": {"gain": gain},
        "domains": {"level": "nonnegative"},
    }
    fit = _seal(
        original_route="abstain",
        original_action="undetermined",
        scientific_report="earlier-decision",
        order=[name, "persistence"],
        continuation={"selected": {"model": model}},
        channel_scope={"domains": model["domains"]},
        layout={
            "initial": ["level", "meter"],
            "inputs": ["forcing"],
            "auxiliaries": [],
            "covariates": ["speed"],
        },
    )
    panel = _seal(
        previous=fit["artifact_sha256"],
        scientific_report=fit["scientific_report"],
        order=fit["order"],
    )
    proposal = _seal()
    choice = _seal(
        name=None, compact=proposal["artifact_sha256"], parent=panel["artifact_sha256"]
    )
    return (
        {"decision": panel, "ctx": {"fit": fit, "parent": _seal(route="abstain")}},
        proposal,
        choice,
    )


def _request():
    return {
        "time": [0.0, 0.5, 1.0],
        "initial": {"level": 2.0, "meter": 1.0},
        "inputs": {"forcing": [1.0, 2.0, 3.0]},
        "auxiliaries": {},
        "covariates": {"speed": 0.5},
    }


@pytest.mark.parametrize("name", ["refined_checkpoint", "saved_fit", "additional_fit"])
def test_recovered_round_trip_with_algebraic_output_and_inactive_edge(name):
    source = _bundle(name)
    r = json.loads(json.dumps(api.export(source, name), allow_nan=False))
    assert r["numerical_only"] and r["origin"]["original_route"] == "abstain"
    assert r["domains"] == {"level": "nonnegative", "meter": "unassessed"}
    assert r["measured_starts"] == ["level"]
    assert api.graph(r) == {"level": ["level", "speed"], "meter": ["level"]}
    api.graph(r)["level"].append("fake")
    source[0]["ctx"]["fit"]["continuation"]["selected"]["model"]["parameters"][
        "gain"
    ] = 8.0
    e = _request()
    pred = api.predict(r, [e])[0]
    assert pred["meter"][0] == 4.0 and pred["level"][-1] == pytest.approx(
        2 * math.exp(-0.5), abs=1e-4
    )
    assert api.predict(r, [e, e | {"inputs": {"forcing": [4.0, 8.0, 1.0]}}]) == [
        pred,
        pred,
    ]
    with pytest.raises(ValueError, match="Unverified"):
        api.export(source, name)


def test_reject_unavailable_changed_or_mismatched_records():
    b = _bundle(gain=1.0)
    assert "forcing" in api.graph(api.export(b, "saved_fit"))["level"]
    for name in ["original", "additional_fit", "joint_revision", "midpoint", "made_up"]:
        with pytest.raises(ValueError):
            api.export(b, name)
    broken = b[0], _seal(x=0), b[2]
    with pytest.raises(ValueError, match="upstream"):
        api.export(broken, "persistence")
    r = api.export(b, "persistence")
    assert api.predict(r, [_request()]) == [{"level": [2.0] * 3, "meter": [1.0] * 3}]
    for k, v in [("domains", {}), ("dependencies", {}), ("method", "original")]:
        with pytest.raises(ValueError, match="Unverified"):
            api.graph(r | {k: v})
        with pytest.raises(ValueError, match="Unverified"):
            api.predict(r | {k: v}, [_request()])


@pytest.mark.parametrize(
    "change",
    [
        {"targets": {}},
        {"inputs": {"forcing": [1.0]}},
        {"time": [1.0, 1.0, 1.0]},
        {"time": [0.0, math.nan, 2.0]},
        {"initial": {"meter": 1.0, "level": -1.0e-30}},
        {"covariates": {"speed": math.inf}},
        {"covariates": {}},
    ],
)
def test_reject_wrong_requests(change):
    r = api.export(_bundle(), "saved_fit")
    with pytest.raises(ValueError, match="request 1"):
        api.predict(r, [_request(), _request() | change])


def test_failure_does_not_trigger_fallback_or_clip():
    r = api.export(_bundle(gain=-6.0), "saved_fit")
    with pytest.raises(ValueError, match="nonnegative"):
        api.predict(r, [_request()])


@pytest.mark.parametrize("value", [[2, 1], [2, 1, math.nan], [1, 2, 3], [2, 1, -1e-20]])
def test_detect_malformed_or_unsafe_rollout(monkeypatch, value):
    monkeypatch.setattr(api, "_run", lambda *args: {"level": value, "meter": [1, 2, 3]})
    with pytest.raises(ValueError):
        api.predict(api.export(_bundle(), "persistence"), [_request()])


def test_archive_checks_forecasts_and_rejections():
    b = _bundle(gain=-6.0)
    req = _request()
    ref = {
        "methods": {"selected": "persistence"},
        "attempts": {
            "saved_fit": {
                "status": "forecast",
                "warnings": ["level outside nonnegative domain"],
            },
            "persistence": {
                "status": "forecast",
                "predicted": {"level": [2.0] * 3, "meter": [1.0] * 3},
                "warnings": [],
            },
        },
    }
    out = audit._review(b, {"a": req}, {"a": ref})
    assert out["selected"] == {"persistence": 1}
    assert out["methods"]["saved_fit"]["rejected"].keys() == {"a"}
    ref["attempts"]["persistence"]["predicted"]["level"][-1] = 0
    with pytest.raises(ValueError, match="Curve mismatch"):
        audit._review(b, {"a": req}, {"a": ref})


def test_training_checkpoint_reauthenticates_requests_and_seal(tmp_path, monkeypatch):
    from autoformalism.rebuttal.prefit_replay import sealed_write

    request = _request()
    row = {k: v for k, v in request.items() if k != "initial"}
    key = "synthetic/full"
    row.update(
        trajectory_id="train_000",
        targets={"level": [2.0, 2.0, 2.0], "meter": [1.0, 1.0, 1.0]},
    )
    bundle = _bundle()
    choice = {"public": content_hash(["example", [row]])}
    # Keep the real numerical bundle intact while simulating the upstream binding.
    monkeypatch.setattr(audit.release, "packet", lambda _: ("example", [row]))
    monkeypatch.setattr(audit.policy, "restore", lambda *_: (*bundle[:2], choice))
    calls = []

    def review(*args):
        calls.append(True)
        return {"checked": True}

    monkeypatch.setattr(audit, "_review", review)
    root, archive = tmp_path / "audit", tmp_path / "input"
    binding = content_hash(["receipt", key, {"train_000": request}])
    values = {"train_000": {"attempts": {}}}
    sealed_write(
        archive / "joint/issued" / key / "curves.json",
        {"plan": binding, "value": values},
    )
    choice["artifact_sha256"] = "choice"
    config = {
        "choices": "receipt",
        "packets": {key: ["choice", content_hash([binding, values])]},
    }
    task = archive, root, key, "plan", config
    assert audit._packet(task) == audit._packet(task) == (key, {"checked": True})
    assert calls == [True]
    row["targets"]["meter"][-1] += 1.0
    with pytest.raises(ValueError, match="Unverified"):
        audit._packet(task)
    row["targets"]["meter"][-1] -= 1.0
    checkpoint = root / key / "replay.json"
    data = json.loads(checkpoint.read_text())
    data["value"]["checked"] = False
    checkpoint.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        audit._packet(task)
