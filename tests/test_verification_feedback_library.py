"""Common revision menus on arbitrary role names, including no calibration data."""

from collections import Counter
from dataclasses import asdict, replace

import pytest

from scripts.feedback_paths.graph import restore
from scripts.flow_verifier.language import Claim, Line, Program
from scripts.independent_verifier.training import Training
from scripts.joint_construction import replay
from scripts.process_evidence import stocks
from scripts.verification_feedback import library
from tests.test_feedback_paths_fit import oscillator
from tests.test_process_evidence_interpret import B


def sample():
    rows, m = oscillator()
    q = Claim("gain_via", "u1", "y1", "internal")
    program = Program((Line("line", (q,), (), False),))
    t = Training.prepare(B, rows)
    parent = {"option": {"model": asdict(m)}, "result": {"theta": [0.5] * 10}}
    return program, t, parent


def test_menu_is_reproducible_without_prose_and_without_sibling_results():
    p, t, m = sample()
    original = library.options(library.Task.make(t, p), m)
    b, rows = replay.rename(t.brief, t.rows)
    tt = Training.prepare(b, rows)
    assert library.options(library.Task.make(tt, p), m) == original
    assert original["options"] and original["basis"] not in original["options"]
    assert (
        sum(original["dropped"].values()) + len(original["options"])
        == original["counts"]["emitted"]
    )
    assert any(v["source"] == "local" for v in original["options"].values())
    for k, v in original["options"].items():
        assert restore(b, v["model"]).key == k
    with pytest.raises(ValueError):
        library.Task.make(replace(t, noisy=True), p)


def test_shared_process_separates_a_perfect_regression_from_no_regression(monkeypatch):
    p, t, _ = sample()
    q = Claim("common_loss", "y1", "y1", "internal")
    task = replace(library.Task.make(t, p), claims=(q,))
    m = stocks.shared("y1", "z1", ("u1",), "sat", False, False)
    start = [0.1] * 7
    monkeypatch.setattr(stocks, "generate", lambda *_: ([(0.0, m, start)], 1))
    counts = Counter()
    measured, *reversed_args = library.extras(task, counts)
    assert counts == {"stock_regressions": 1}
    assert measured["screen"] == 0.0 and measured["seeds"][0] == start
    assert reversed_args and all(row["screen"] is None for row in reversed_args)
    assert all(row["seeds"] == [None, None] for row in reversed_args)
