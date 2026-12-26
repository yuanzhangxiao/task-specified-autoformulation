"""Round-trip an invented sealed task with no search or model selection."""

import json
from dataclasses import asdict

import pytest

from autoformalism.benchmarks.audited_release import seal
from scripts.controlled_recovery import replay
from scripts.feedback_paths import graph, integrate
from scripts.formal_evaluation import identity as ids
from tests.test_controlled_recovery import rows
from tests.test_feedback_paths_campaign import brief


def fixture(tmp_path, *, noisy=False, applicable=True):
    b = brief()
    token = "anon"
    root = tmp_path / "intake" / token
    raw = [
        r | {"trajectory_id": f"train_{i:03}", "covariates": {}}
        for i, r in enumerate(rows())
    ]
    seal(root / "task.json", b.task.model_dump(mode="json"))
    (root / "proposer_prompt.txt").write_text(b.text)
    seal(
        root / "observation.json", {"percent": int(noisy), "post_start_errors": "none"}
    )
    seal(root / "train.json", {"name": "train", "rows": raw})
    files = {p.name: ids.sha(p) for p in root.iterdir()}
    intake = tmp_path / "intake.json"
    intake.write_text(json.dumps({"packets": {token: {"files": files}}}))
    code = files["proposer_prompt.txt"][:16]
    index = ids.write(
        tmp_path / "staging.json",
        {
            "intake": ids.sha(intake),
            "tasks": {f"{code}/{tag}": {"intake": token} for tag in ("A", "B", "full")},
        },
    )
    model = graph.Model(
        ("zero",),
        (
            graph.Flow(("+z1",), "level", ("u1",)),
            graph.Flow(("+y1",), "level", ("z1",)),
        ),
    )
    key = f"{code}/full"
    eq = tmp_path / "equations.json"
    report = ids.write(
        eq,
        {
            "tasks": {
                key: {
                    "key": key,
                    "packet": token,
                    "settings": integrate.Data.prepare(b, raw).info,
                    "equations": {
                        "a": {"model": asdict(model), "theta": [0.01, 0.01]},
                        "b": {"parent": "placeholder"},
                    },
                }
            }
        },
    )
    reading = tmp_path / "readings.json"
    one = {"source": "u1", "target": "y1", "kind": "adaptation"}
    votes = ids.write(
        reading, {"consensus": {code: {"claims": [one, one] if applicable else []}}}
    )
    return key, {
        "dest": tmp_path / "run",
        "pilot": tmp_path,
        "staging": index[ids.DIGEST],
        "readings": reading,
        "reading_pin": votes[ids.DIGEST],
        "equations": eq,
        "equation_pin": report[ids.DIGEST],
    }


def test_checked_replay_and_resume(tmp_path, monkeypatch):
    key, options = fixture(tmp_path)
    original = replay.run(**options)
    task = original["tasks"][key]
    assert len(task["contrasts"]) == 1
    (report,) = task["slots"]["a"]["checks"]
    assert report["counts"]["supported"] == 1
    assert report["legacy"] == {"informative": 1, "reproduced": 0}
    assert report["status"] == "conflict"
    assert task["slots"]["b"]["reason"] == "no_exported_vector"

    def unexpected(*args):
        raise AssertionError("Resume did fresh work")

    monkeypatch.setattr(replay, "inspect", unexpected)
    assert replay.run(**options) == original
    point = next((options["dest"] / "points").glob("*.json"))
    record = json.loads(point.read_bytes())
    record["result"]["status"] = "other"
    point.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="digest"):
        replay.run(**options)


def test_unchanged_data_required_on_resume(tmp_path):
    _, options = fixture(tmp_path)
    replay.run(**options)
    with pytest.raises(ValueError, match="commitment"):
        replay.run(**(options | {"reading_pin": "0" * 64}))
    data = tmp_path / "intake/anon/train.json"
    data.write_text("{}")
    with pytest.raises(ValueError, match="Changed training packet"):
        replay.run(**options)


def test_noise_declined_and_unrelated_claims_do_not_open_training(tmp_path):
    _, noisy = fixture(tmp_path / "a", noisy=True)
    with pytest.raises(ValueError, match="noiseless"):
        replay.run(**noisy)
    key, unused = fixture(tmp_path / "b", applicable=False)
    (tmp_path / "b/intake/anon/train.json").unlink()
    record = replay.run(**unused)
    assert record["tasks"][key] == {"status": "no_adaptation_requirement"}
