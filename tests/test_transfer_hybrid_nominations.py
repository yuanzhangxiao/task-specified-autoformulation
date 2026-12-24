import json
from dataclasses import replace

import numpy as np

from scripts.hypothesis_expansion import delivery
from scripts.transfer_hybrid import campaign
from scripts.transfer_hybrid import nominations as q
from scripts.transfer_hybrid import records as r


def public():
    u = np.random.default_rng(2).normal(size=(4, 48, 3))
    t = r.Training(
        r.Sample(u, np.roll(u[:, :, 2], 2, axis=1)),
        np.zeros(4, dtype=int),
        "General actuator",
        0.2,
    )
    return t, q.messages(t)


def reply(obj):
    return {"status": "responded", "finish": "stop", "content": json.dumps(obj)}


def pair():
    return {
        "name": "stored charge",
        "hypothesis": "charge remains",
        "driver": "x2",
        "mode": "lag",
        "sign": "positive",
        "doubling": "open",
    }


def test_no_validation_leakage_and_two_stage_cache():
    task, data = public()
    a = task.full.x.copy()
    b = task.full.y.copy()
    a[-1] = 1e5
    b[-1] = 1e6
    assert q.messages(replace(task, full=r.Sample(a, b))) == data
    assert data["summaries"]["level_and_square"]["x3"]["lag"] == 2
    assert "stored charge" not in str(q.make(data, [pair()]).messages)
    batches, first = campaign.generate({"test": data})
    assert len(first) == len(batches) == 2
    assert all(len(delivery.files(b)) == 5 for b in batches.values())
    stage, keys = campaign.generate(
        {"test": data}, {k: {"states": [pair()]} for k in first}
    )
    assert len(stage) == len(keys) == 2 and not set(keys.values()) & set(first.values())
    assert (
        campaign.generate({"test": data}, {k: {"states": []} for k in first})[0] == {}
    )


def test_strict_hypotheses_and_missing_expressions():
    _, data = public()
    call = q.make(data)

    def read(fields):
        return q.read_states(reply({"states": [pair() | fields]}), call)["states"]

    assert read({}) == [pair()]
    for field in (
        {"mode": "switch"},
        {"driver": "y"},
        {"name": "\n"},
        {"rate": "tiny"},
    ):
        assert not read(field)
    duplicate = reply({"states": [pair(), pair()]})
    assert len(q.read_states(duplicate, call)["states"]) == 1
    assert (
        q.read_states(duplicate | {"finish": "length"}, call)["status"] == "truncated"
    )
    assert not q.read_states(
        duplicate | {"content": '{"states":[], "states":[]}'}, call
    )["states"]
    math = q.make(data, [pair()])
    assert not q.read_forms(reply({"h2": ["X"]}), math)["groups"]
    assert q.read_forms(reply({"h1": ["abs(X)", ""]}), math)["groups"] == {
        "h1": ["abs(X)"]
    }
