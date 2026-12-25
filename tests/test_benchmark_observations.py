"""Observation quality controls have their own randomness and public boundary."""

import json
from dataclasses import replace

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.schemas.public_fitting import PublicSplit
from scripts.benchmark_observations import Draw, generate, training_condition

DRAW = Draw("circuit", 7234, 0, 5)


def sample() -> PublicSplit:
    rows = [
        {
            "trajectory_id": key,
            "time": [0.0, 1.0, 3.0, 4.0],
            "targets": {"z": [0.0] * 4, "y": [0.0, offset, 0.0, 0.0]},
            "external_inputs": {"u": [1.0, 8.0, 0.0, 3.0]},
            "auxiliaries": {"a": [-1.0, -2.0, -3.0, 5.0]},
            "fixed_covariates": {"c": 5.0},
        }
        for key, offset in [("first", 1.0), ("second", 3.0)]
    ]
    return PublicSplit(name="train", rows=rows, fingerprint=content_sha256(rows))


def test_controls_keep_public_design_and_calibrated_start():
    clean = sample()
    base = clean.model_dump(mode="json")
    obs, law = training_condition(clean, DRAW)
    assert clean.model_dump(mode="json") == base
    assert law["target_sd"] == {"y": 0.05, "z": 0.0}
    assert law["constant_targets"] == ["z"]
    assert obs["fingerprint"] == content_sha256(obs["rows"])
    for before, after in zip(base["rows"], obs["rows"], strict=True):
        for key in (
            "trajectory_id",
            "external_inputs",
            "auxiliaries",
            "time",
            "fixed_covariates",
        ):
            assert before[key] == after[key]
        assert after["targets"]["z"] == before["targets"]["z"]
        assert after["targets"]["y"][0] == before["targets"]["y"][0]
        assert after["targets"]["y"][1:] != before["targets"]["y"][1:]
    replica = clean.model_copy(update={"rows": clean.rows[::-1]})
    assert obs["rows"] == training_condition(replica, DRAW)[0]["rows"][::-1]
    plain, law0 = training_condition(clean, replace(DRAW, percent=0))
    assert plain == base and law0["post_start_errors"] == "none"


def test_repeatable_gaussian_without_clipping_and_separate_random_streams():
    signal = np.zeros(30001)
    identity = {"panel": "A", "event": "control", "channel": "y", "reference_sd": 2.0}
    raw = DRAW.measure(signal, **identity)
    assert raw[0] == 0 and raw.min() < 0
    assert abs(raw.mean()) < 0.003 and abs(raw.std() - 0.1) < 0.003
    assert np.array_equal(raw, DRAW.measure(signal, **identity))
    for draw, fields in [
        (replace(DRAW, percent=10), {}),
        (replace(DRAW, replicate=1), {}),
        (replace(DRAW, seed=10293), {}),
        (replace(DRAW, system="alias2"), {}),
        (DRAW, {"panel": "B"}),
        (DRAW, {"event": "different"}),
        (DRAW, {"channel": "x"}),
    ]:
        assert (
            abs(np.corrcoef(raw, draw.measure(signal, **(identity | fields)))[0, 1])
            < 0.03
        )


def test_publish_once_and_resume(tmp_path):
    path = tmp_path / "training.json"
    output = tmp_path / "new"
    seal(path, sample().model_dump(mode="json"))
    before = path.read_bytes()
    result = generate(path, output, DRAW)
    assert before == path.read_bytes()
    assert generate(path, output, DRAW) == result
    assert sorted(p.name for p in (output / "public").iterdir()) == [
        "observation.json",
        "train.json",
    ]
    assert (
        read_seal(output / "public" / "train.json")
        == training_condition(sample(), DRAW)[0]
    )
    law = read_seal(output / "public" / "observation.json")
    assert all(name not in law for name in ("seed", "replicate", "system", "source"))
    with pytest.raises(ValueError, match="differs"):
        generate(path, output, replace(DRAW, replicate=1))
    with pytest.raises(ValueError, match="separate"):
        generate(path, tmp_path, DRAW)
    (output / "public" / "train.json").write_text(json.dumps({"oops": 1}))
    with pytest.raises(ValueError, match="differs"):
        generate(path, output, DRAW)


def test_bad_fingerprint_and_linked_outputs_fail_closed(tmp_path):
    payload = sample().model_dump(mode="json")
    original = tmp_path / "in.json"
    malformed = tmp_path / "bad.json"
    output = tmp_path / "out"
    seal(original, payload)
    seal(malformed, payload | {"fingerprint": "stale"})
    with pytest.raises(ValueError, match="fingerprint"):
        generate(malformed, output, DRAW)
    assert not output.exists()
    (output / "public").mkdir(parents=True)
    (output / "public" / "train.json").symlink_to(original)
    with pytest.raises(ValueError, match="Linked"):
        generate(original, output, DRAW)
    assert read_seal(original) == payload


def test_splits_and_invalid_scales_fail_closed():
    with pytest.raises(ValueError, match="training"):
        training_condition(sample().model_copy(update={"name": "val"}), DRAW)
    for change in ({"seed": True}, {"replicate": -1}, {"percent": -10}, {"system": ""}):
        with pytest.raises(ValueError):
            replace(DRAW, **change)
    with pytest.raises(ValueError):
        DRAW.measure([1, 2], reference_sd=1.0, panel="test", event="1", channel="y")
    for bad in (float("nan"), -1.0, float("inf")):
        with pytest.raises(ValueError):
            DRAW.sd(bad)
