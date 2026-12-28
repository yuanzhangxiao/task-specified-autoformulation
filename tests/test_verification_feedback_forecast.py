"""Question and answer guardrails for the blinded forecast boundary."""

from copy import deepcopy

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback import forecast


def study():
    trial = {"formula": "one"}
    key = "fit-" + ids.content_hash(trial)
    p = {"code": "hash", "reading": "doc", "token": "p", "covered": True, "files": {}}
    return {
        panel: (
            p | {"panel": panel},
            {
                "records": {key: trial},
                "choices": {f"{panel}/feedback/forecast": {"key": key}},
                "decisions": {},
            },
        )
        for panel in forecast.panels.PANELS
    }


def test_do_not_mix_different_prompts_or_formulae():
    data = study()
    out = forecast.combine("hash/full", data, "token", {"sd": [1]})
    assert len(out["records"]) == 1
    assert len(out["choices"]) == len(data)
    bad = deepcopy(data)
    bad["current"][0]["reading"] = "other"
    with pytest.raises(ValueError, match="evidence"):
        forecast.combine("hash/full", bad, "token", {})
    key = next(iter(data["current"][1]["records"]))
    bad = deepcopy(data)
    bad["current"][1]["records"][key] = {"formula": "two"}
    with pytest.raises(ValueError, match="Ambiguous"):
        forecast.combine("hash/full", bad, "token", {})
    del data["current"]
    with pytest.raises(ValueError, match="Incomplete"):
        forecast.combine("hash/full", data, "token", {})


def test_reject_truth_or_wrong_task_before_simulating(tmp_path):
    name = "code/full"
    lock = "frozen"
    pin = ids.write(
        tmp_path / name / "questions.json",
        {
            "key": name,
            "lock": lock,
            "request": {"packet": "p", "batch": []},
            "targets": [1],
        },
    )[ids.DIGEST]
    book = ids.write(tmp_path / "manifest.json", {"lock": lock, "tasks": {name: pin}})[
        ids.DIGEST
    ]
    with pytest.raises(ValueError, match="Expected exactly"):
        forecast.questions(tmp_path, lock, book, {name: {}}, {})
    with pytest.raises(ValueError, match="tasks or lock"):
        forecast.questions(tmp_path, "other", book, {name: {}}, {})
