"""No study files are needed. All scoring uses small temporary fixtures."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts.orion_assessment import generate, records, score, systems


def test_certificates_held_inputs_and_observational_pairs():
    blocks = systems.designs()
    assert blocks == systems.designs()
    members = [m for d in blocks for m in d["members"]]
    assert len(members) == len({m["name"] for m in members}) == 144
    streams = [d["signal_seed"] for d in blocks] + [m["noise_seed"] for m in members]
    assert len(set(streams)) == len(streams)
    for d in blocks:
        rng = np.random.default_rng(d["signal_seed"])
        for m in d["members"]:
            systems.witness(d, m["label"])
        for _ in range(2):
            x = systems.commands(d, rng)
            if len(d["members"]) == 2:
                y, z = (systems.response(d, m["label"], x) for m in d["members"])
                np.testing.assert_array_equal(y, z)
            if d["stratum"] in {"weak", "return"}:
                u, v = x[:, d["query"]], x[:, 1 - d["query"]]
                assert np.count_nonzero(u[:, -1]) == 0
                assert np.count_nonzero(np.max(abs(u), axis=1)) == systems.EVENTS // 2
                for j in np.flatnonzero(np.max(abs(u), axis=1)):
                    assert any(
                        not np.any(a) and np.array_equal(b, v[j])
                        for a, b in zip(u, v, strict=True)
                    )


@pytest.mark.parametrize("family", systems.FAMILIES)
def test_exact_flow_matches_separate_integration_and_timing(family):
    d = next(r for r in systems.designs() if r["family"] == family)
    n = len(d["time"])
    x = np.zeros((1, 2, n))
    u, v = x[0, d["query"]], x[0, 1 - d["query"]]
    u[1:5], u[7:13], u[-1] = -0.8, 1.1, 0.2
    v[3:10], v[11:] = 0.2, -0.7
    w, r, s = 0.0, 0.0, 0.0
    expected = []
    for i, t in enumerate(d["time"]):
        a, b = u[i], v[i]
        if family == "feedback":
            drive = np.tanh(1.4 * a + 0.32 * a * b)
            effect = (r + 0.17 * drive) * (1 + 0.25 * np.tanh(b))
        elif family == "cascade":
            drive = (1 + 0.3 * np.tanh(b)) * a**2 / (a**2 + 0.5)
            effect = s * (1 + 0.25 * w)
        elif family == "adaptation":
            drive = np.tanh(a)
            effect = r - 0.85 * s
        else:
            drive, effect = a, r
        expected.append(d["start"] + 0.36 * b + 0.54 * w + d["gain"] * effect)
        if i + 1 == n:
            break

        def rhs(_, state, level=b, source=drive):
            h, m, z = state
            rate = d["rate"]
            dm = rate * (source - m)
            if family == "feedback":
                dm *= 1 - 0.45 * m
            dz = rate * (m - z) if family == "cascade" else rate * 0.22 * (source - z)
            return d["rival_rate"] * (level - h), dm, dz

        step = solve_ivp(
            rhs,
            (t, d["time"][i + 1]),
            [w, r, s],
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        )
        assert step.success
        w, r, s = step.y[:, -1]
    np.testing.assert_allclose(
        systems.response(d, "H", x)[0], expected, atol=1e-11, rtol=0
    )
    x0 = x.copy()
    x0[:, d["query"]] = 0
    change = systems.response(d, "C", x)[0] - systems.response(d, "C", x0)[0]
    np.testing.assert_array_equal(change != 0, u != 0)


def test_exact_noise_and_reproducibility():
    d = systems.designs()[-1]
    packets = generate._panels(d)
    assert packets == generate._panels(d)
    for m in d["members"]:
        packet = packets[m["name"]]
        rng = np.random.default_rng(m["noise_seed"])
        for section in ("a", "b"):
            panel = packet[section]
            expected = systems.response(d, m["label"], np.array(panel["x"]))
            expected[:, 1:] += rng.normal(0, packet["sd"], size=expected[:, 1:].shape)
            np.testing.assert_array_equal(panel["y"], expected)
            np.testing.assert_array_equal(expected[:, 0], d["start"])
        assert packet["a"]["x"] != packet["b"]["x"]
        packet["b"]["y"][0][0] += 1
        with pytest.raises(ValueError, match="common"):
            generate.validate(packet)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    designs = systems.designs()
    sample = [designs[0], designs[-1]]
    monkeypatch.setattr(systems, "designs", lambda: sample)
    root = tmp_path / "fixture"
    receipt = generate.prepare(root)
    assert not (root / "public").exists() and not (root / "manifest.json").exists()
    assert generate.prepare(root) == receipt
    with pytest.raises(ValueError, match="Changed"):
        generate.release(root, "bad")
    assert not (root / "public").exists()
    sha = receipt["protocol"]
    assert generate.release(root, sha) == generate.release(root, sha)
    index = records.read(root / "manifest.json", receipt["manifest"])
    assert len(index) == 3
    return root, sha, index


def test_resumption_and_one_immutable_submission(tiny, tmp_path, monkeypatch):
    root, sha, index = tiny
    submit = tmp_path / "trial.json"
    entries = {
        name: {"keep": ["C", "H", "N"], "prob": None, "reason": "open"}
        for name in index
    }
    digest = records.save(submit, records.encode(entries))
    with pytest.raises(ValueError, match="digest"):
        score.score(root, submit, "bad", sha)
    incomplete = tmp_path / "bad.json"
    bad = records.save(incomplete, b"{}")
    with pytest.raises(ValueError, match="roster"):
        score.score(root, incomplete, bad, sha)
    assert not (root / "private" / "submission.json").exists()
    assert not (root / "scored").exists()
    original = records.read

    def guarded(path, expected=None):
        if path.name == "truth.json":
            assert (
                root / "private" / "submission.json"
            ).read_bytes() == submit.read_bytes()
            assert original(root / "private" / "lock.json")["submission"] == digest
        return original(path, expected)

    monkeypatch.setattr(records, "read", guarded)
    receipt = score.score(root, submit, digest, sha)
    assert score.score(root, submit, digest, sha) == receipt
    result = records.read(root / "scored" / "summary.json", receipt["digest"])
    assert result["all"]["inclusion"]["count"] == 3
    assert result["all"]["brier_issued"] is None
    assert result["indistinguishable"]["both_labels_on_both_members"]["count"] == 1
    assert result["indistinguishable"]["both_labels_per_packet"]["count"] == 2
    entries[next(iter(index))]["keep"] = []
    new = tmp_path / "different.json"
    changed = records.save(new, records.encode(entries))
    with pytest.raises(ValueError, match="Conflicting"):
        score.score(root, new, changed, sha)


@pytest.mark.parametrize("issue", ["extra", "tamper", "code", "private", "receipt"])
def test_tampering_fails_closed(tiny, monkeypatch, issue):
    root, sha, index = tiny
    if issue == "extra":
        (root / "public" / "more.json").write_text("{}")
    elif issue == "tamper":
        (root / "public" / (next(iter(index)) + ".json")).write_text("{}")
    elif issue == "code":
        monkeypatch.setattr(records, "sources", lambda: {})
    elif issue == "private":
        (root / "private" / "truth.json").write_text("{}")
    else:
        block = root / "private" / "blocks" / "0000.json"
        body = records.read(block)
        body["body"]["index"] += 1
        block.write_bytes(records.encode(body))
    with pytest.raises(ValueError):
        generate.release(root, sha)


@pytest.mark.parametrize(
    "issue",
    [
        {"keep": ["N", "N"]},
        {"keep": "N"},
        {"keep": ["U"]},
        {"keep": [[]]},
        {"prob": [True, 0, 0]},
        {"prob": [-0.2, 0.8, 0.4]},
        {"prob": [1, 0]},
        {"prob": [0.4, 0.5, 0.2]},
        {"reason": None},
        {"another": 0},
    ],
)
def test_invalid_submission(issue):
    row = {"keep": ["N"], "prob": None, "reason": "ok", **issue}
    with pytest.raises(ValueError):
        score.validate({"opaque": row}, {"opaque": ""})


@pytest.mark.parametrize("bad", [b'{"a":1,"a":2}', b'{"a":1e400}', b'{"a":NaN}', b"[]"])
def test_strict_json(bad):
    with pytest.raises(ValueError):
        records.decode(bad)


def test_empty_and_wrong_singleton_power_brier_and_withholding():
    inputs = [
        ("H", "H", [0, 0, 1]),
        ("H", "", None),
        ("C", "H", [0, 0, 1]),
        ("C", "CH", None),
        ("N", "C", [0.5, 0.5, 0]),
        ("N", "NC", None),
    ]
    result = score.metrics([score.Item(k, frozenset(keep), p) for k, keep, p in inputs])
    assert result["size_counts"] == [1, 3, 2, 0]
    assert result["inclusion"]["rate"] == 0.5
    assert result["correct_given_singleton"]["rate"] == 1 / 3
    assert result["false_ban_power"]["rate"] == 3 / 4
    assert result["false_ban_power_with_inclusion"]["rate"] == 1 / 2
    assert result["wrongful_ban_challenge"]["rate"] == 1 / 2
    assert result["memory_power"]["rate"] == 1 / 2
    assert result["false_memory"]["rate"] == 1 / 4
    assert result["withheld"]["rate"] == 0.5
    assert result["brier_issued"] == 2.5 / 3
    assert result["clauses"]["N"]["binary_brier_issued"] == 0.25 / 3
    assert result["clauses"]["NC"]["binary_brier_issued"] == 1 / 3
    for clause in result["clauses"].values():
        assert (
            sum(
                clause[k]["count"]
                for k in ("support", "challenge", "unresolved", "inconsistent")
            )
            == 6
        )


def test_projection_all_class_and_set_combinations():
    for label, flags in product(records.CLASSES, product((False, True), repeat=3)):
        keep = frozenset(k for k, f in zip(records.CLASSES, flags, strict=True) if f)
        m = score.metrics([score.Item(label, keep, None)])
        assert m["inclusion"]["count"] == int(label in keep)
        assert m["memory_power"]["rate"] == (
            float(keep == {"H"}) if label == "H" else None
        )
        for name, scores in m["clauses"].items():
            assert scores["support"]["count"] == int(
                bool(keep) and all(k in name for k in keep)
            )
            assert scores["challenge"]["count"] == int(
                bool(keep) and all(k not in name for k in keep)
            )
            assert scores["inconsistent"]["count"] == int(not keep)
            assert scores["binary_brier_issued"] is None
