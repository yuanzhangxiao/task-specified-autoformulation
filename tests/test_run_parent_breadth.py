"""Equal search ceilings, repaired branches, final gates and screening risk."""

from copy import deepcopy
from pathlib import Path

import pytest

from autoformalism.staged_topology import content_hash
from scripts import parent_breadth_checks as gates
from scripts import run_parent_breadth as study
from tests.test_candidate_fitting import _case


def _packet(n=1):
    c, s, train = _case()
    rows = []
    for j in range(n):
        spec = deepcopy(s)
        spec["formula"]["parameters"]["a"] += 0.01 * j
        tag = "direct" if j == 4 else "original"
        rows.append(
            study.audit._identify(spec)
            | {
                "screen": "repairable" if j == 4 else "eligible",
                "variants": [{"name": tag, "spec": spec}],
            }
        )
    return {
        "pool": rows,
        "previous": [r["exact"] for r in rows[:2]],
        "contract": c,
        "train": train,
        "data": {"fold_sha256": content_hash(train)},
        "blockers": {},
        "responses": {"required": []},
    }


def test_real_replay_guards_retry_and_advice(tmp_path):
    packet = _packet()
    spec = packet["pool"][0]["variants"][0]["spec"]
    good = gates.deep(tmp_path / "a", packet, spec, 400, "test")
    assert good["eligible"] and good["nmse"] < 1e-15
    assert good["routing"]["action"] == "retain_for_selection"
    assert good["retry_calls"] == 0
    assert good["checks"]["paired"]
    assert any(k.endswith("/predicted_min") for k in good["checks"]["paired"])
    capped = gates.deep(tmp_path / "b", packet, spec, 48, "test")
    assert not capped["eligible"]
    assert capped["routing"]["action"] == "recover_same_equations"
    assert 0 < capped["retry_calls"] < capped["calls"] <= 48
    packet["blockers"] = {"u": "no_control"}
    with pytest.raises(ValueError, match="Unscreened"):
        gates.probe(packet, spec, 0, 20)


def test_secondary_channel_own_extreme_and_opposite_extreme():
    pair = {"driver": "u", "target": "a", "on": "train_1", "off": "train_0", "start": 1}
    a = {"a": [0, 4, 0, 0], "b": [0, 0, 2, -1]}
    p = {"a": a["a"], "b": [0, 0, 1, -4]}
    z = dict.fromkeys(a, [0] * 4)
    curves = [
        {"trajectory_id": "train_1", "observed": a, "predicted": p},
        {"trajectory_id": "train_0", "observed": z, "predicted": z},
    ]
    report = {"response_shape": {"pairs": [pair]}, "fit": {"scales": {"a": 1, "b": 2}}}
    losses = gates._paired(curves, report)
    assert losses["u/a/train_1/train_0/1/b/focal"] == 0
    assert losses["u/a/train_1/train_0/1/b/max"] == 0.25
    assert losses["u/a/train_1/train_0/1/b/predicted_min"] == 2.25


@pytest.mark.parametrize("budget", [1200, 2400, 8000])
def test_equal_caps_and_nonrank_routes(budget):
    for width, (middle, final) in study.SIZES.items():
        a, b, c = study._caps(budget, width, middle, final)
        assert 0 < a < b < c <= 4000
        assert width * a + middle * b + final * c <= budget
    entries = study._entries(_packet(6))
    scores = {k: {"nmse": float(i) if i < 3 else None} for i, k in enumerate(entries)}
    chosen = study._survivors(entries, scores, 4, keep_old=True)
    assert {"p01", "p02", "p05"} <= chosen.keys()
    assert chosen["p05"] == "repair"
    assert "exploration" in chosen.values()
    with pytest.raises(ValueError, match="Expected"):
        study._caps(1199, 2, 2, 2)


def test_missing_trials_never_count_as_coverage(tmp_path):
    packet = _packet()
    packet["pool"][0]["variants"] = []
    packet["pool"][0]["screen"] = "repair_pending"
    result, _ = study._arm(tmp_path, "empty", packet, 6, 1200, True)
    assert result["training_nmse"] is None and result["calls"] == 0
    assert result["shortfall"] == 5 and result["eligible_coverage"] == 0
    assert result["exhaustive"]["winner_retained"] is None


def test_replayed_arms_charge_shared_work_and_detect_lost_winner(tmp_path, monkeypatch):
    packet = _packet(24)
    parents = study._entries(packet)
    ranked = {k: {"nmse": float(i)} for i, k in enumerate(list(parents)[:6])}
    retained = study._survivors(parents, ranked, 4, keep_old=True)
    hidden = min(set(ranked) - set(retained))

    def probe(packet, spec, start, cap):
        i = round(
            100
            * (
                spec["formula"]["parameters"]["a"]
                - parents["p01"]["spec"]["formula"]["parameters"]["a"]
            )
        )
        return {"nmse": float(i), "calls": cap}

    def deep(directory, packet, spec, cap, pin):
        key = Path(directory).name.split("-")[0]
        score = 0.0 if key == hidden else 1.0
        return {
            "nmse": score,
            "per_target": {"y": score},
            "eligible": True,
            "parameters": 3,
            "calls": cap,
            "retry_calls": 10,
            "sensitivity_calls": 5,
        }

    monkeypatch.setattr(gates, "probe", probe)
    monkeypatch.setattr(gates, "deep", deep)
    rows = [
        study._arm(tmp_path, "initial", packet, w, 2400, True)[0] for w in study.SIZES
    ]
    for row in rows:
        assert row["calls"] == row["reserved"] <= 2400
        assert row["retry_calls_included"] > 0
        assert row["roster"] == rows[-1]["roster"][: row["width"]]
    assert rows[1]["repair_calls_included"] > 0
    assert rows[1]["winner"] != hidden
    assert rows[1]["exhaustive"]["winner"] == hidden
    assert rows[1]["exhaustive"]["winner_retained"] is False
    monkeypatch.setattr(gates, "probe", lambda *_: pytest.fail("repeated probe"))
    monkeypatch.setattr(gates, "deep", lambda *_: pytest.fail("repeated fit"))
    assert study._arm(tmp_path, "initial", packet, 6, 2400, True)[0] == rows[1]
    with pytest.raises(ValueError, match="identity"):
        study._arm(tmp_path, "changed", packet, 6, 2400, True)


def test_fitting_subset_isolated_and_resume_refuses_changed_budget(
    tmp_path, monkeypatch
):
    packet = _packet(4)
    packet["blockers"] = {"u": "no_match"}
    for r in packet["pool"]:
        r.update(variants=[], screen="insufficient_input_evidence")
    identifiers = [r["trajectory_id"] for r in packet["train"]] + ["train_3"]
    missing = study.study.splits(identifiers)["fold-1"]
    data = packet["data"] | {"omitted": missing}
    packet["data"] = data

    def prepare(_, omit):
        assert omit == missing
        return packet

    monkeypatch.setattr(study, "_code", lambda: {"version": "test"})
    monkeypatch.setattr(
        study.engine,
        "_input",
        lambda _, omit: ("", [], data if omit else {"events": identifiers}),
    )
    monkeypatch.setattr(study.pools, "prepare", prepare)
    monkeypatch.setattr(gates, "deep", lambda *_: pytest.fail("blocked subset"))
    first = study.run(tmp_path, study.study.TASKS[0], "fold-1", 2400)
    assert first["training_only"] and first["blockers"]
    assert not any(r["winner"] or r["calls"] for r in first["arms"].values())
    monkeypatch.setattr(study.pools, "prepare", lambda *_: pytest.fail("regenerated"))
    assert study.run(tmp_path, study.study.TASKS[0], "fold-1", 2400) == first
    with pytest.raises(ValueError, match="differs"):
        study.run(tmp_path, study.study.TASKS[0], "fold-1", 2300)
    (tmp_path / "pool.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        study.run(tmp_path, study.study.TASKS[0], "fold-1", 2400)
