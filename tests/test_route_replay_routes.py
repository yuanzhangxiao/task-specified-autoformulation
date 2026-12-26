"""Small controls for mixed-route assembly, duplicate schedules and strict admission."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.route_replay import archive, routes, study


def example(monkeypatch):
    names = ["ode", "last"]
    item = {
        "order": names,
        "design": {},
        "artifact_sha256": "decision",
        "reviews": {k: {"method": k} for k in names},
    }
    info = {
        "layout": {
            "initial": ["v"],
            "inputs": ["e"],
            "auxiliaries": [],
            "covariates": [],
        },
        "domains": {"v": "positive"},
        "measured_starts": ["v"],
    }
    models = {
        k: info
        | {
            "method": k,
            "artifact_sha256": "id-" + k,
            "equations": {"variables": []} if k == "ode" else {},
        }
        for k in names
    }
    events = [
        {
            "time": [0.0, 1.0],
            "initial": {"v": 0.5},
            "inputs": {"e": [0.0, z]},
            "auxiliaries": {},
            "covariates": {},
        }
        for z in (1.0, -1.0)
    ]

    def compute(record, series):
        predictions = []
        for q in series:
            z = q["inputs"]["e"][-1] if record["method"] == "ode" else 0.0
            if z < 0:
                raise ValueError("outside positive domain")
            predictions.append({"v": [q["initial"]["v"], q["initial"]["v"] + z]})
        return predictions

    monkeypatch.setattr(routes.realize, "predict", compute)
    monkeypatch.setattr(routes.rollout, "_flags", lambda *_: {})
    return item, models, events


def batch(item, models, events):
    records = [routes.rollout.route(item, models, e, compare=True) for e in events]
    digest = content_hash(
        [content_hash(x["attempts"][x["method"]]["predicted"]) for x in records]
    )
    return {"decision": item["artifact_sha256"], "records": records}, digest


def test_mixed_replay_and_unseen_eligibility(monkeypatch):
    item, models, events = example(monkeypatch)
    with pytest.raises(ValueError, match="positive"):
        routes.realize.predict(models["ode"], events)
    given, h = batch(item, models, events)
    kind, res = routes.fitting(item, models, events, given, h)
    assert kind == "numerical_only"
    assert all(not x["scientific_eligible"] for x in res)
    assert [x["method"] for x in res] == ["ode", "last"]
    assert res[1]["failures"]["ode"]["reason"] == "outside positive domain"
    assert res[1]["predicted"] == {"v": [0.5, 0.5]}
    assert res[0] == routes.original(item, models, events[0], allowed=False)
    with pytest.raises(ValueError, match="input-only"):
        routes.original(item, models, events[1] | {"targets": {}}, allowed=False)
    assert not routes.original(item, models, events[1], allowed=True)[
        "scientific_eligible"
    ]


def test_repeats_and_no_switch_on_accuracy(monkeypatch):
    item, models, events = example(monkeypatch)
    rows = events[:1] * 2
    rec, pin = batch(item, models, rows)
    kind, values = routes.fitting(item, models, rows, rec, pin)
    assert kind == "equation" and values[0] == values[1]
    assert values[0]["scientific_conclusion"] == "unresolved"
    assert values[0]["failures"] == {}
    with pytest.raises(ValueError, match="digest"):
        routes.fitting(item, models, rows, rec, "bad")
    models["ode"]["equations"] = {}
    assert routes.fitting(item, models, rows, rec, pin)[0] == "numerical_only"


@pytest.mark.parametrize(
    "fault", ["design", "model", "order", "missing", "earlier", "reason", "curve"]
)
def test_fails_closed_on_stale_or_switched_route(monkeypatch, fault):
    item, models, events = example(monkeypatch)
    original, h = batch(item, models, events)
    changed = deepcopy(original)
    row = changed["records"][1]
    if fault in {"design", "model"}:
        row[fault] = "replacement"
    elif fault == "order":
        changed["records"].reverse()
    elif fault == "missing":
        del row["attempts"]["ode"]
    elif fault == "earlier":
        row["attempts"]["ode"]["status"] = "forecast"
    elif fault == "reason":
        row["attempts"]["ode"]["reason"] = "different failure"
    else:
        row["attempts"]["last"]["predicted"]["v"][1] += 0.01
    with pytest.raises(ValueError):
        routes.fitting(item, models, events, changed, h)


@pytest.mark.parametrize(
    "bad", [[-1.0, 1.0], [0.5, True], [0.5, float("nan")], [0.5], [0.6, 1.0]]
)
def test_invalid_fallback_is_never_credited(monkeypatch, bad):
    item, models, events = example(monkeypatch)
    monkeypatch.setattr(routes.realize, "predict", lambda *_: [{"v": bad}])
    with pytest.raises(ValueError):
        routes.original(item, models, events[0], allowed=True)


def test_slot_limits_and_paths():
    slot = {"tag": "refit0", "calls": 1, "audits": [{}], "status": "ok"}
    out = archive.costs([slot])
    assert out["effort"]["refit"]["calls"] == 1
    assert out["effort"]["expand"]["slots"] == 0
    for bad in ({"calls": 37}, {"audits": [{}] * 4}, {"cap": 90}, {"tag": "other"}):
        with pytest.raises(ValueError):
            archive.costs([slot | bad])
    for key in ("../x", "/tmp/path", "a//b", ".", ""):
        with pytest.raises(ValueError):
            study.safe(key)
