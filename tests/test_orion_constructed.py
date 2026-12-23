"""Synthetic custody, exact solutions and scoring tests. No real study files."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.orion_assessment import records as io
from scripts.orion_constructed import (
    design,
    generate,
    mechanism,
    receipts,
    release,
    score,
)


def test_reproducible_balanced_design_and_equal_law_certificates():
    all_designs = design.designs()
    assert all_designs == design.designs()
    members = [m for d in all_designs for m in d["members"]]
    assert Counter(m["label"] for m in members) == dict.fromkeys("NCH", 96)
    assert len({m["name"] for m in members}) == 288
    assert {d["query"] for d in all_designs} == {0, 1, 2}
    assert {len(d["roles"]) for d in all_designs} == {2, 3}
    streams = [s for m in members for s in m["noise"].values()]
    streams.extend(s for d in all_designs for s in d["signals"].values())
    assert len(streams) == len(set(streams))
    for d in all_designs:
        assert 17 <= len(d["time"]) <= 33
        for m in d["members"]:
            mechanism.certify(d, m["label"])
        for section in ("a", "b"):
            x = design.commands(d, section)
            design.verify(d, x)
            assert len(x) == (2 * d["pairs_a"] if section == "a" else 16)
            assert np.all(x[:, :, 0] == 0)
            if section == "a":
                q = x[:, d["query"]]
                assert np.any(q[:, -1] != 0) and np.any(
                    (q[:, -1] == 0) & np.any(q != 0, axis=1)
                )
            y = [mechanism.clean(d, m["label"], x) for m in d["members"]]
            np.testing.assert_array_equal(y[0], y[-1])
            np.testing.assert_array_equal(y[0][:, 0], d["start"])


@pytest.mark.parametrize("family", design.FAMILIES)
def test_separate_continuous_solver_and_query_equality(family):
    d = next(d for d in design.designs() if d["family"] == family)
    d = {**d, "roles": [2, 0, 1], "query": 2}
    x = np.zeros((2, 3, len(d["time"])))
    x[:, 0, 1:] = 0.22
    x[:, 1, 6:] = -0.77
    x[1, 2, 3:7] = 0.94
    x[1, 2, -1] = -0.2
    # Current-only can see the final input. A state cannot.
    y0, y1, y2 = [mechanism.clean(d, c, x) for c in "NCH"]
    np.testing.assert_array_equal(y0[0], y0[1])
    np.testing.assert_array_equal(y1[0] != y1[1], x[1, 2] != 0)
    assert y2[0, 3] == y2[1, 3] and y2[0, 7] != y2[1, 7]
    no_final = x.copy()
    no_final[1, 2, -1] = 0
    np.testing.assert_array_equal(mechanism.clean(d, "H", no_final), y2)
    # Integrate each held segment independently with a general ODE solver.
    state = np.zeros(3)
    for j, t in enumerate(d["time"]):
        z, s, w = state
        v, b, u = x[1, :, j]
        base = 0.48 * w
        if family != "linear":
            base += 0.31 * np.sin(1.6 * v) - 0.24 * b + 0.13 * v * b
        history = z
        if family == "transport":
            history *= 1 + 0.35 * np.tanh(w)
        if family == "opponent":
            history -= 1.15 * s
        assert y2[1, j] == pytest.approx(
            d["start"] + base + d["gain"] * history, abs=2e-11
        )
        if j + 1 == len(d["time"]):
            break

        def rhs(_, state, u=u, v=v, b=b):
            a, c, h = state
            k = d["rate"]
            dz, ds = k * (u - a), 0.0
            if family == "binding":
                level = (
                    u * (1 + 0.35 * np.tanh(v)) / (1 + 0.8 * u**2 + 0.22 * np.tanh(b))
                )
                dz = k * (1 + d["saturation"] * u**2 + 0.22 * np.tanh(b)) * (level - a)
            if family == "resonance":
                r = d["decay"]
                dz = c
                ds = (r * r + d["omega"] ** 2) * (u * (1 + 0.38 * v) - a) - 2 * r * c
            if family == "transport":
                dz = k * np.sinh(np.arctan(u * (1 + 0.32 * np.tanh(v - b))) - a)
            if family == "opponent":
                level = u * u / (0.32 + u * u) * (1 + 0.35 * np.tanh(v + b))
                k *= 1 + 0.5 * np.tanh(v)
                dz, ds = k * (level - a), k * (a - c)
            return dz, ds, d["rival"] * (v + 0.45 * b - h)

        step = solve_ivp(
            rhs, (t, d["time"][j + 1]), state, method="DOP853", rtol=1e-12, atol=1e-14
        )
        assert step.success
        state = step.y[:, -1]


def test_noise_streams_and_no_post_initial_reuse():
    d = design.designs()[-1]
    batch = generate.simulate(d)
    for m in d["members"]:
        result = batch[m["name"]]
        for panel in ("a", "b"):
            public = result["public"][panel]
            obs = public if panel == "a" else result["held"]
            x = np.asarray(public["x"])
            y = mechanism.clean(d, m["label"], x)
            rng = np.random.default_rng(m["noise"][panel])
            y[:, 1:] += rng.normal(0.0, d["sd"], y[:, 1:].shape)
            np.testing.assert_array_equal(y, obs["y"])
            np.testing.assert_array_equal(y[:, 0], d["start"])
    first, second = batch.values()
    assert first["public"]["b"] == second["public"]["b"]
    assert first["held"] != second["held"]


@pytest.fixture
def roster(tmp_path, monkeypatch):
    root = tmp_path / "fresh"
    designs = design.designs()
    sample = [designs[0], designs[-1]]
    monkeypatch.setattr(design, "designs", lambda: sample)
    reg = generate.prepare(root)
    assert generate.prepare(root) == reg
    assert not (root / "manifest.json").exists()
    assert not (root / "public").exists()
    p = reg["protocol"]
    with pytest.raises(ValueError):
        generate.publish(root, "wrong")
    assert generate.publish(root, p) == generate.publish(root, p)
    idx = io.read(root / "manifest.json", reg["manifest"])
    assert len(idx) == 3
    for n, h in idx.items():
        packet = io.read(root / "public" / (n + ".json"), h)
        assert set(packet) == {"time", "query", "sd", "a", "b"}
        assert set(packet["a"]) == {"x", "y"} and set(packet["b"]) == {"x"}
    assert not (root / "b.json").exists()
    assert not (root / "b-release.json").exists()
    return root, p, idx


def test_two_external_locks_and_repeated_decisions(roster, tmp_path, monkeypatch):
    root, p, idx = roster
    bank = tmp_path / "method.json"
    pin = io.save(bank, io.encode({"ids": sorted(idx)}))
    methods = {
        "base": {
            n: {"keep": ["N", "C", "H"], "prob": None, "reason": "open"} for n in idx
        },
        "other": {
            n: {"keep": ["H"], "prob": [0, 0, 1], "reason": "fixed"} for n in idx
        },
    }
    trial = tmp_path / "decisions.json"
    sub = io.save(trial, io.encode({"methods": methods}))
    with pytest.raises(FileNotFoundError):
        score.score(root, p, pin, trial, sub)
    with pytest.raises(ValueError, match="digest"):
        release.release(root, p, bank, "wrong")
    assert not (root / "b.json").exists()
    original = io.read

    def confirmed(path, expected=None):
        if path.name == "held.json":
            assert original(root / "private" / "bank-lock.json")["bank"] == pin
        if path.name == "truth.json":
            assert (
                original(root / "private" / "decision-lock.json")["submission"] == sub
            )
            assert (
                root / "private" / "submission.json"
            ).read_bytes() == trial.read_bytes()
        return original(path, expected)

    monkeypatch.setattr(io, "read", confirmed)
    rec = release.release(root, p, bank, pin)
    assert rec == release.release(root, p, bank, pin)
    assert set(io.read(root / "b.json", rec["b"])) == set(idx)
    other = tmp_path / "different.json"
    alt = io.save(other, b'{"other":1}')
    with pytest.raises(ValueError, match="Conflicting"):
        release.release(root, p, other, alt)
    with pytest.raises(ValueError):
        score.score(root, p, alt, trial, sub)
    with pytest.raises(ValueError, match="digest"):
        score.score(root, p, pin, trial, "wrong")
    incomplete = tmp_path / "only.json"
    bad = io.save(incomplete, io.encode({"methods": {**methods, "missing": {}}}))
    with pytest.raises(ValueError, match="roster"):
        score.score(root, p, pin, incomplete, bad)
    assert not (root / "private" / "submission.json").exists()
    report = score.score(root, p, pin, trial, sub)
    assert report == score.score(root, p, pin, trial, sub)
    result = io.read(root / "scored" / "summary.json", report["digest"])
    assert result["blocks"] == 2 and result["packets"] == 3
    assert result["methods"]["base"]["all"]["inclusion"]["count"] == 3
    assert result["methods"]["other"]["reward"]["counts"] == [1, 1, 1]
    change = result["comparisons"][0]
    assert change["block_mean_delta"] == 0.75 and change["packet_mean_delta"] == 1
    assert change["blocks_improved_tied_worse"] == [1, 1, 0]
    assert change["transitions"]["inclusion"]["left_only"] == 2
    new = tmp_path / "new.json"
    replacement = io.save(new, io.encode({"methods": {"base": methods["base"]}}))
    with pytest.raises(ValueError, match="Conflicting"):
        score.score(root, p, pin, new, replacement)


@pytest.mark.parametrize(
    "change", ["receipt", "code", "held", "extra", "roster", "gate", "before_score"]
)
def test_drift_and_missing_artifacts_fail_closed(roster, tmp_path, monkeypatch, change):
    root, p, idx = roster
    bank = tmp_path / "receipt"
    pin = io.save(bank, b"specified")
    if change == "receipt":
        path = next((root / "private" / "blocks").glob("*.json"))
        body = io.read(path)
        body["body"]["block"] = "tampered"
        path.write_bytes(io.encode(body))
        with pytest.raises(ValueError, match="block"):
            generate.prepare(root)
        return
    if change == "code":
        monkeypatch.setattr(receipts, "sources", lambda: {})
    elif change == "extra":
        (root / "public" / "unexpected.json").write_bytes(b"{}")
    elif change == "held":
        (root / "private" / "held.json").write_bytes(b"{}")
    elif change == "roster":
        (root / "public" / (next(iter(idx)) + ".json")).write_bytes(b"{}")
    else:
        release.release(root, p, bank, pin)
        file = "b-release.json" if change == "gate" else "b.json"
        (root / file).write_bytes(b"{}")
        with pytest.raises(ValueError):
            score.score(root, p, pin, bank, pin)
        assert not (root / "private" / "submission.json").exists()
        return
    with pytest.raises(ValueError):
        release.release(root, p, bank, pin)
    assert not (root / "b.json").exists()
