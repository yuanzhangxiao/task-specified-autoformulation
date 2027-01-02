"""Peak, interaction, conditioning and disclosure controls from small arrays."""

from copy import deepcopy
from math import sqrt

import pytest

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import effects
from scripts.information_revision import comparison as c
from scripts.separate_protection import policy
from scripts.separate_review import outcomes, replay


def test_peak_sets_distinguish_wrong_sign_quiet_and_absent():
    y = [0, -1, -0.81, 0.1, 0.1, 0.96]
    positive = outcomes.match_peak(y, [0, -0.1, 0, 0, 0, 1.1], 1)
    assert positive["capture"] and positive["timely"]
    wrong = outcomes.match_peak(y, [0, 1, 0, 0, 0, 0], 1)
    assert wrong["informative_sd"] and not wrong["capture"]
    both = outcomes.match_peak([1, 0, 0], [1, 0, 0.01], 1)
    assert both["quiet"]
    alone = outcomes.match_peak([0, 0, 0], [0, 0, 0.011], 1)
    assert not alone["quiet"] and not alone["informative_sd"]
    low = outcomes.match_peak(y, [0, 0, -1, 0, 0, 0], 1)
    assert low["timely"]
    with pytest.raises(ValueError):
        outcomes.match_peak(y, y[:-1], 1)
    with pytest.raises(ValueError):
        outcomes.match_peak(y, y, 0)


def test_reconstructed_ledgers_and_mixed_history():
    times = list(range(5))
    row = {"time": times, "initial": {"y": 0}, "covariates": {}, "auxiliaries": {}}
    schedules = {
        str(i): row | {"inputs": {"u": [0, 0, i // 2, 0, 0], "v": [0, 0, i % 2, 0, 0]}}
        for i in range(4)
    }
    training = [{"targets": {"y": [-1, 1]}}]
    truth = {"y": [[0.0, 0.0, 0.0, i, 0.0] for i in range(4)]}
    responses = {
        str(i): {
            "forecast": {
                "served": "b" if i == 3 else "a",
                "curve": {
                    "time": times,
                    "targets": {"y": [0.0, 0.5 * (i == 3), 0.0, i + 1.0, 0.0]},
                    "fallback": i == 3,
                },
            }
        }
        for i in range(4)
    }
    variance = c.variances(training)
    metrics = c.scores(responses, truth, variance)
    scores = metrics | effects.decompose(responses, truth, variance, metrics)
    result = {s: [] for s in ("events", "features", "scores", "prefix")}
    data = type("Data", (), {"rows": training})
    for name in policy.ARMS:
        base = {"arm": name, "job": "system/s0", "batch": "shape"}
        outcomes._append(
            result,
            base,
            data,
            schedules,
            truth,
            variance,
            scores,
            responses,
            {"primary": "a"},
        )
    assert len(result["features"]) == 8 * len(policy.ARMS)
    assert scores["decomposition"]["mean"] == pytest.approx((1 + 0.125**2) / 4)
    assert scores["decomposition"]["interaction"] == pytest.approx(0.125**2 / 4)
    stats = outcomes._prefix(result["prefix"])["prior"]
    assert stats["beyond_1e-8"] == 2 and stats["routes"]["mixed"] == 2
    assert stats["max_sd"] == pytest.approx(0.5)
    pairs = outcomes.peak_totals(result["features"], "paired")
    assert all(
        v["capture"]["lost"] == v["capture"]["gained"] == 0 for v in pairs.values()
    )
    lost = deepcopy(result["features"])
    lost.pop(next(i for i, v in enumerate(lost) if v["axis"] != "level"))
    with pytest.raises(ValueError):
        outcomes.peak_totals(lost, "paired")


def test_reversed_event_lists_use_same_attribution_order():
    batches = {"c": {"y": 3, "a": 5}, "b": {"x": 1, "z": 2}}
    opposite = {k: dict(reversed(v.items())) for k, v in reversed(batches.items())}

    def event_order(raw):
        return [
            (b, s, n)
            for b, batch in outcomes.canonical_cases(raw).items()
            for s, n in batch.items()
        ]

    assert event_order(batches) == event_order(opposite)
    assert list(batches["c"]) == ["y", "a"]


def test_consumes_the_matching_dual_release_only(tmp_path, monkeypatch):
    token = p.digest({"version": 1})
    envelope = {
        "replayed": True,
        "action": "score-once",
        "schedules": token,
        "panels": {"demo": {}},
    }
    path = tmp_path / "release-forecasts.json"
    path.write_bytes(p.encode(envelope))

    def authorized(base, custody, digest, study):
        assert digest == token and study == "x"
        return {"panels": {"demo": {}}}

    monkeypatch.setattr(replay.release, "authorized", authorized)
    receipt, _ = replay._bundle(tmp_path, None, p.sha(path), "x")
    assert receipt == envelope
    path.write_bytes(p.encode(envelope | {"replayed": False}))
    with pytest.raises(ValueError):
        replay._bundle(tmp_path, None, p.sha(path), "x")
    records = [
        {"stamp": "a", "state": "ordinary", "max_sd": sqrt(2), "rms_sd": 1.0}
    ] * 2
    results = replay.summarize(
        [*records, {"stamp": "b", "state": "integration_failed", "max_sd": None}]
    )
    assert results["unique"] == 2 and results["unverified"] == 1
    assert results["deliveries"] == 3 and results["worst_rms_sd"] == 1
