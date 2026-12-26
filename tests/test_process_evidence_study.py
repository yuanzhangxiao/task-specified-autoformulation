"""Do not change the scientific plan or exceed the registered budget on resume."""

from dataclasses import asdict

import pytest

from scripts.feedback_paths.integrate import Data
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.process_evidence import study
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator


def test_full_work_identity_and_deterministic_resume(tmp_path, monkeypatch):
    data, m = oscillator()
    b = brief()
    d = Data.prepare(b, data)
    option = locks.plain({"model": asdict(m), "start": 0, "focus": False})
    args = [tmp_path, b, d, "trial", "run", option, [], False]
    name, pin = study.execute(args)
    assert study.execute([*args[:-1], True]) == (name, pin)
    p = ids.read(tmp_path / "run.json", pin)
    assert 1 <= p["diagnostic"]["calls"] <= 108
    p["diagnostic"]["calls"] = 109
    with pytest.raises(ValueError, match="work"):
        study.charge(option, p, "trial")

    def forbid(*a, **kw):
        raise AssertionError("Expected cached attempt")

    monkeypatch.setattr(study.optimize, "attempt", forbid)
    assert study.execute(args) == (name, pin)
    args[3] = "different input"
    with pytest.raises(ValueError, match="input"):
        study.execute(args)
    with pytest.raises(ValueError):
        study.fit_cases(tmp_path, {}, "pin", 0)
