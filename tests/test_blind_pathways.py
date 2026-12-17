"""Blind decisions must survive relabeling, leakage checks and negative controls."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.signal import lsim

from autoformalism.research import blind_pathways as routes
from scripts import run_blind_pathways as run


def _probe(rows):
    return routes.diagnose(rows, initialization=run.START, tolerance=0.01)


def test_clean_sign_proof_changes_with_direction_not_name():
    for seed in (0, 1):
        rows, truth = run.control(seed, "direct")
        driver = truth["active"]
        result = _probe(rows)
        excluded = result[driver]["y0"]["excluded"]
        assert "independent" in excluded and "current_only" in excluded
        assert ("nondecreasing" in excluded) == (seed == 1)
        assert ("nonincreasing" in excluded) == (seed == 0)
        assert not result[truth["sham"]]["y0"]["excluded"]
        assert not result[driver]["y0"]["scalar_crossing"]
        for r in rows:
            r["inputs"]["rename"] = r["inputs"].pop(driver)
        assert _probe(rows[::-1])["rename"] == result[driver]
        blocked = routes.diagnose(rows, initialization="free", tolerance=0.01)
        assert not blocked["rename"]["y0"]["excluded"]


def test_crossing_requires_same_forcing_after_first_witness():
    rows, _ = run.control(1, "direct")
    a, b = rows[:2]
    for e in (a, b):
        e["time"] = [0.0, 1.0, 2.0, 3.0, 4.0]
        e["inputs"] = {"x": [0.0, 0.0, 0.0, 0.0, 0.0]}
        e["targets"] = {"y": [0.0, 0.0, 0.0, 0.0, 0.0]}
    b["inputs"]["x"][1] = 1.0
    b["targets"]["y"] = [0.0, -1.0, -3.0, 2.0, 1.0]
    result = _probe([a, b])["x"]["y"]
    assert result["scalar_crossing"]["times"] == [2.0, 3.0]
    assert {"nonincreasing", "nondecreasing"} <= result["excluded"].keys()
    b["inputs"]["x"][3] = 1.0
    assert not _probe([a, b])["x"]["y"]["scalar_crossing"]
    for r in (a, b):
        r["auxiliaries"] = {"w": r["inputs"]["x"]}
    assert not _probe([a, b])["x"]["y"]["excluded"]


@pytest.mark.parametrize("refine", [False, True])
def test_omitted_observation_not_used_for_fit(refine):
    rows, _ = run.control(3, "mediated")
    first = routes.construct(rows, initialization=run.START, refine=refine)
    changed = deepcopy(rows)
    changed[0]["targets"]["y0"][7] += 1000
    held = rows[0]["trajectory_id"]
    second = routes.construct(changed[::-1], initialization=run.START, refine=refine)
    for a, b in zip(first["entries"], second["entries"], strict=True):
        for form in routes.FORMS:
            scores = [dict(e["alternatives"][form]["folds"][held]) for e in (a, b)]
            assert scores[0].pop("omitted_mse") != scores[1].pop("omitted_mse")
            assert scores[0] == scores[1]
            i = 1 + first["names"].index(a["driver"])
            for kind in ("direct", "mediated"):
                if form not in ("both", kind):
                    assert scores[0][kind][i] == 0


def test_equations_replay_independent_integrator():
    rows, _ = run.control(9, "both")
    graph = routes.construct(rows, initialization=run.START, refine=True)
    for e in graph["entries"]:
        for option in e["alternatives"].values():
            losses = []
            for r in rows:
                t = r["time"]
                m = option["folds"][r["trajectory_id"]]
                signal = np.column_stack(
                    [np.ones(len(t)), *(r["inputs"][k] for k in graph["names"])]
                )
                _, actual, _ = lsim(
                    (
                        np.array([[-m["decay"], 1], [0, -m["pole"]]]),
                        np.asarray([m["direct"], m["mediated"]]),
                        np.array([[1.0, 0]]),
                        np.zeros((1, signal.shape[1])),
                    ),
                    signal,
                    t,
                )
                pred = routes.predict(m, graph["names"], t, 0.0, r["inputs"])
                np.testing.assert_allclose(pred, actual, atol=1e-9)
                mse = float(np.mean(np.subtract(pred, r["targets"]["y0"])[1:] ** 2))
                assert mse == pytest.approx(m["omitted_mse"], abs=1e-10)
                losses.append(mse)
            sd = np.std(np.concatenate([r["targets"]["y0"] for r in rows]))
            assert np.mean(losses) / sd**2 == pytest.approx(option["omitted_nmse"])


def test_aliases_abstain_and_test_events_rejected():
    rows, _ = run.control(8, "mediated", confounded=True)
    result = routes.construct(rows, initialization=run.START)
    assert all(
        e["decision"]["confidence"] == "unresolved" and not e["decision"]["preferred"]
        for e in result["entries"]
    )
    rows[0]["trajectory_id"] = "test_00"
    with pytest.raises(ValueError, match="train"):
        routes.construct(rows, initialization=run.START)


def test_resume_after_freeze_and_wrong_plan_rejected(tmp_path):
    rows, _ = run.control(0, "direct")
    masked, names = run.mask(rows)
    key = run.content_hash(masked)
    job = {key: masked}
    lock = run._freeze(tmp_path, job, False, 1)
    assert run._freeze(tmp_path, job, False, 1) == lock
    assert names["u0"] == "u0"
    assert run.read_branch(tmp_path, lock, key)["entries"]
    with pytest.raises(ValueError):
        run._freeze(tmp_path, job, True, 1)
    with pytest.raises(ValueError):
        run.read_branch(tmp_path, lock | {"plan": "wrong"}, key)
