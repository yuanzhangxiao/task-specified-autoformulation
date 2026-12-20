import numpy as np
import pytest

from scripts.response_window_replay import evaluate, refit, repeat, run
from tests.test_orion_cycles import point, waves


def test_answers_unchanged_on_new_grids():
    rows = waves()
    data, _ = refit.loop.phase._oriented(refit.loop.prepare(rows)[-1])
    pairs = refit.build([refit.Aligned(e.t, e.u, e.y) for e in data])
    score, _ = evaluate(data, pairs, point())
    original = refit.inspect(refit.loop.search.Judge(data), pairs, point())
    assert score["level"] == pytest.approx(original["level"], abs=1e-6)
    assert score["prefix"] is None
    record = {"trials": {"parent": {"model": {}}}, "pairs": ["different"]}
    with pytest.raises(ValueError):
        repeat(rows, record, {})


def test_separation(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, tmp_path / "earlier", [], 1)


def test_paired_replay():
    rows = waves()
    for r in rows:
        r["targets"]["motion"][0] = 0.3
    data, _ = refit.loop.phase._oriented(refit.loop.prepare(rows)[-1])
    op = refit.build([refit.Aligned(e.t, e.u, e.y) for e in data])
    m = {
        "parameters": dict(zip(refit.loop.NAMES, point().tolist(), strict=True)),
        "work": {},
    }
    old = {
        "trials": {"parent": {"model": m}},
        "pairs": op.links,
        "choices": {"parent": "parent", "level": "parent", "raw_level": "parent"},
        "work": {"level": 2},
        "failures": {"level-2": "mesh"},
    }
    stage = {
        "level-2": {
            "point": point().tolist(),
            "arm": "level",
            "weight": 0.0,
            "converged": False,
        }
    }
    d = repeat(rows, old, stage)
    assert d["choices"]["level"] == "parent"
    assert d["choices"]["raw_level"] == "level-2"
    assert np.array_equal(
        refit.parameter_point(d["trials"]["level-2"]["model"]), point()
    )
