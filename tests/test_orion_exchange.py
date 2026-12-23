"""Independent stress fixture checks. Never open a study artifact."""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np
import pytest

from scripts.orion_assessment import records as io
from scripts.orion_assessment import systems
from scripts.orion_assessment.score import Item
from scripts.orion_exchange import generate, receipts, score, simulation


def test_design_balance_freshness_and_matched_support():
    ds = simulation.designs()
    assert ds == simulation.designs()
    assert len(ds) == len({d["block"] for d in ds}) == 192
    counts = Counter((d["family"], d["label"], d["stratum"]) for d in ds)
    assert len(counts) == 24 and set(counts.values()) == {8}
    ids = {name for d in ds for name in d["ids"].values()}
    streams = {d[k] for d in ds for k in ("noise_seed", "signal_seed")}
    assert len(ids) == 960 and len(streams) == 384
    assert all(len(k) == 24 for k in ids)
    for d in ds:
        rng = np.random.default_rng(d["signal_seed"])
        for _ in range(2):
            x = systems.commands(d, rng)
            clean = systems.response(d, d["label"], x)
            simulation.check_pairs(d, x, clean)
            a = x[:, d["query"]]
            assert np.count_nonzero(a[:, 0]) == np.count_nonzero(a[:, -1]) == 0
            assert sum(np.all(a == 0, axis=1)) == 8
            assert (np.max(abs(a)) < 0.1) == (d["stratum"] == "weak")


def test_invalid_control_pairs():
    d = simulation.designs()[0]
    x = systems.commands(d, np.random.default_rng(32))
    clean = systems.response(d, d["label"], x)
    with pytest.raises(ValueError, match="Incorrect clean"):
        simulation.check_pairs({**d, "label": "H"}, x, clean)
    x[0, 1 - d["query"], -1] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        simulation.check_pairs(d, x, clean)


def test_common_random_numbers_and_assignment_dependence():
    seed = 6613
    q = np.zeros((10, 25))
    q[:, 4:12] = 1

    def draw(x):
        return simulation.noise_paths(x, np.random.default_rng(seed))

    active, inactive, negative = draw(q), draw(q * 0), draw(-q)
    for law in simulation.LAWS:
        # Before the first altered input all paths agree across assignment.
        np.testing.assert_array_equal(active[law][:, :3], inactive[law][:, :3])
        if law != "violation":
            np.testing.assert_array_equal(active[law], inactive[law])
            np.testing.assert_array_equal(active[law], negative[law])
    off = inactive["violation"]
    np.testing.assert_array_equal(off, active["iid"])
    assert np.any(active["violation"][:, -1] != off[:, -1])
    offset = (active["violation"][:, 3:] - negative["violation"][:, 3:]) / 1.9
    assert np.allclose(offset, offset[:, 0, None])
    assert np.all(np.isclose(offset, -3) | np.isclose(offset, 1 / 3))
    np.testing.assert_allclose(
        (active["violation"][:, 3:] + negative["violation"][:, 3:]) / 2,
        np.sqrt(1 - 0.95**2) * off[:, 3:],
        atol=1e-14,
    )
    ratio = active["heavy"] / active["ar"]
    assert np.allclose(ratio, ratio[:, 0, None]) and len(np.unique(ratio[:, 0])) == len(
        q
    )


def test_laws_have_standard_scale_and_distinct_covariances():
    q = np.zeros((100000, 9))
    q[:, 3:6] = 1
    draws = simulation.noise_paths(q, np.random.default_rng(3102218914))
    for law, v in draws.items():
        assert np.max(np.abs(v.mean(axis=0))) < 0.025
        assert np.max(np.abs(v.std(axis=0) - 1)) < (0.12 if law == "heavy" else 0.025)

    def corr(law, i):
        v = draws[law]
        return np.corrcoef(v[:, i], v[:, i + 1])[0, 1]

    assert abs(corr("iid", 0)) < 0.02
    assert corr("ar", 0) == pytest.approx(0.95, abs=0.01)
    assert corr("heavy", 0) == pytest.approx(0.95, abs=0.03)
    assert corr("nonstationary", 0) == pytest.approx(0.05, abs=0.015)
    assert corr("nonstationary", -2) == pytest.approx(0.98, abs=0.01)
    assert corr("violation", -2) == pytest.approx(0.95**2, abs=0.015)
    assert np.mean(draws["violation"][:, -1] ** 3) < -1.8


def test_submission_order_and_pair_counts():
    def item(t, keep):
        return Item(t, frozenset(keep), None)

    changes = score.transitions(
        [
            (item("C", "CH"), item("C", "H")),
            (item("H", "NCH"), item("H", "H")),
            (item("N", "C"), item("N", "NCH")),
            (item("C", ""), item("C", "")),
        ]
    )
    assert changes["inclusion"] == {
        "total": 4,
        "both": 1,
        "left_only": 1,
        "right_only": 1,
        "neither": 1,
    }
    assert changes["memory_power"]["right_only"] == 1
    assert changes["false_memory"]["right_only"] == 1
    assert changes["wrongful_ban_challenge"]["left_only"] == 1
    assert changes["false_ban_power"]["both"] == 1
    assert changes["false_ban_power_with_inclusion"]["both"] == 0
    assert changes["false_ban_power"]["neither"] == 1
    with pytest.raises(ValueError, match="Different truths"):
        score.transitions([(item("N", "H"), item("C", "H"))])


@pytest.fixture
def small(tmp_path, monkeypatch):
    mini = simulation.designs()[::23][:3]
    monkeypatch.setattr(simulation, "designs", lambda: mini)
    root = tmp_path / "tiny"
    receipt = generate.prepare(root)
    assert generate.prepare(root) == receipt
    assert not (root / "public").exists() and not (root / "manifest.json").exists()
    pin = receipt["protocol"]
    with pytest.raises(ValueError):
        generate.release(root, "unregistered")
    assert generate.release(root, pin) == generate.release(root, pin)
    index = io.read(root / "manifest.json", receipt["manifest"])
    assert len(index) == 15
    return root, pin, index


def test_fresh_noise_exact_starts_and_opaque_packets(small):
    root, sha, index = small
    assert hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest() == sha
    for d in simulation.designs():
        replica = simulation.generate(d)
        for part in ("a", "b"):
            packets = {
                law: io.read(root / "public" / (name + ".json"), index[name])
                for law, name in d["ids"].items()
            }
            ref = packets["iid"]
            starts = set()
            for law, p in packets.items():
                assert p == replica[d["ids"][law]]
                assert set(p) == {"a", "b", "time", "query", "sd"}
                assert set(p[part]) == {"x", "y"}
                assert p[part]["x"] == ref[part]["x"]
                if law != "iid":
                    assert p[part]["y"] != ref[part]["y"]
                starts.update(y[0] for y in p[part]["y"])
                assert p["a"]["x"] != p["b"]["x"]
            assert starts == {d["start"]}


def test_single_or_joint_submission_locked_before_unblinding(
    small, tmp_path, monkeypatch
):
    root, pin, index = small
    open_set = {
        k: {"keep": ["N", "C", "H"], "prob": None, "reason": "open"} for k in index
    }
    current = {
        k: {"keep": ["C"], "prob": [0, 1, 0], "reason": "current"} for k in index
    }
    assert score.methods(io.encode(open_set), index) == {"single": open_set}
    submission = {"methods": {"A": open_set, "B": current}}
    for j, bad in enumerate(
        [
            {},
            {"A": open_set, "B": {}},
            {"bad name": current},
            {"C": {**current, "extra": {}}},
            {"C": None},
        ]
    ):
        path = tmp_path / f"bad{j}.json"
        sha = io.save(path, io.encode({"methods": bad}))
        with pytest.raises(ValueError):
            score.score(root, path, sha, pin)
        assert not (root / "private" / "submission.json").exists()
    raw = io.encode(submission)
    trial = tmp_path / "both.json"
    digest = io.save(trial, raw)
    with pytest.raises(ValueError, match="digest mismatch"):
        score.score(root, trial, "bad", pin)
    assert not (root / "scored").exists()
    original = io.read

    def guarded(path, expected=None):
        if path.name == "truth.json":
            assert (root / "private" / "submission.json").read_bytes() == raw
            assert original(root / "private" / "lock.json")["submission"] == digest
        return original(path, expected)

    monkeypatch.setattr(io, "read", guarded)
    receipt = score.score(root, trial, digest, pin)
    assert score.score(root, trial, digest, pin) == receipt
    result = io.read(root / "scored" / "summary.json", receipt["digest"])
    assert result["packets"] == 15 and result["blocks"] == 3
    a = result["methods"]["A"]
    assert a["by_assumption"]["exchangeable"]["inclusion"]["count"] == 12
    assert a["by_assumption"]["violation"]["withheld"]["count"] == 3
    assert a["all"]["brier_issued"] is None
    assert len(a["iid_to_noise"]) == 4
    assert all(v["inclusion"]["both"] == 3 for v in a["iid_to_noise"].values())
    assert result["comparisons"][0]["by_noise"]["iid"]["inclusion"]["total"] == 3
    trial2 = tmp_path / "only.json"
    digest2 = io.save(trial2, io.encode(open_set))
    with pytest.raises(ValueError, match="Conflicting"):
        score.score(root, trial2, digest2, pin)


@pytest.mark.parametrize("what", ["source", "block", "truth", "manifest", "extra"])
def test_modified_receipt_blocks_resume(small, monkeypatch, what):
    root, pin, _ = small
    if what == "source":
        monkeypatch.setattr(receipts, "sources", lambda: {})
    elif what == "block":
        path = next((root / "private" / "blocks").glob("*.json"))
        entry = io.read(path)
        entry["body"]["id"] = "wrong"
        path.write_bytes(io.encode(entry))
    elif what == "truth":
        (root / "private" / "truth.json").write_bytes(b"{}")
    elif what == "manifest":
        (root / "manifest.json").write_bytes(b"{}")
    else:
        (root / "public" / "extra.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        generate.release(root, pin)
