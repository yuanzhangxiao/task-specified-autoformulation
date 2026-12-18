"""Tests for attribution with missing support, unknowns and multiple faults."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from scripts.specification_diagnosis import diagnose, gaussian_region


@pytest.mark.parametrize(
    "survivors,action",
    [
        ([0], "keep original"),
        ([1], "review specification"),
        ([2], "expand family"),
        ([3], "review both"),
        ([1, 2], "either revision"),
        ([0, 1], "retain alternatives"),
        ([], "check wider family and observation assumptions"),
    ],
)
def test_routing(survivors, action):
    labels = np.array([[1], [0], [1], [0]], bool)
    result = diagnose(
        np.isin(np.arange(4), survivors),
        labels,
        np.array([1, 1, 0, 0], bool),
        np.zeros((4, 4)),
    )
    assert result["action"] == action
    assert result["survivors"] == survivors


def test_conjunction_and_missing_comparisons():
    claims = np.array([[1, 1], [0, 1], [1, 0]], bool)
    keep = np.array([False, True, True])
    d = np.zeros((3, 3))
    r = diagnose(keep, claims, keep, d)
    assert r["specification"]["status"] == "excluded"
    assert all(c["design"] == "identical predictions" for c in r["claims"])
    r = diagnose(keep, claims, ~np.array([True, False, True]), d)
    assert r["family"]["status"] == "mixed"
    r = diagnose(~keep, claims, keep, d)
    assert r["action"] == "expand family"
    r = diagnose(keep, claims & keep[:, None], keep, d)
    assert r["action"] == "missing joint support"
    assert r["specification"]["status"] == "missing comparison"
    with pytest.raises(ValueError):
        diagnose(keep, claims.astype(int), keep, d)


def test_unresolved_is_distinct_from_limited_power():
    mu = np.array([[0.0], [1.0], [5.0]])
    b = np.array([True, False, False])
    r = diagnose(np.ones(3, bool), b[:, None], ~b, cdist(mu, mu), gaussian_alpha=0.05)
    assert r["specification"]["design"] == "insufficient power"
    assert r["specification"]["max_power"] == pytest.approx(0.2595, abs=1e-4)
    r = diagnose(
        np.array([1, 0, 1], bool), b[:, None], b, cdist(mu, mu), gaussian_alpha=0.05
    )
    assert r["specification"]["design"] == "no power certificate"


def test_regions_guard_common_failure_grid_error_and_aliases():
    mu = np.array([[0, 0], [9, 0], [0, 0]])
    y = np.array([[0, 0], [9, 0], [5, 50]])
    r = gaussian_region(mu, y, draws=1999, seed=4)
    assert r.retained.tolist() == [
        [True, False, True],
        [False, True, False],
        [False] * 3,
    ]
    assert r.rank == 1 and r.relative_p[0, 0] == 1
    expanded = gaussian_region(mu, y, draws=1999, seed=4, radii=[9, 0, 0])
    assert expanded.retained[1, 0]
    assert (expanded.retained >= r.retained).all()
    same = gaussian_region(mu[[0, 2]], y, draws=1999, seed=4)
    assert same.rank == 0 and same.retained[0].all()
    full = gaussian_region(mu[:, :1], y[:, :1], draws=1999, seed=4)
    assert full.rank == 1 and not full.retained[2].any()
    far = gaussian_region(mu, [[50, 0]], draws=1999, seed=4)
    assert far.relative_p.max() == 1 and not far.retained.any()
    with pytest.raises(ValueError):
        gaussian_region(mu, y, draws=99, seed=4, radii=[-1, 0, 0])
    with pytest.raises(ValueError):
        gaussian_region(mu, y[:, 0], draws=99, seed=4)


def test_intervention_and_stress_controls():
    from scripts.diagnosis_controls import simulate, stress

    a = simulate([1], 140, 249)
    assert a["crossed"]["detected_family"] == 0
    assert a["crossed"]["ambiguity"]["family"]["identical predictions"] > 0
    ab = simulate([1, 3], 140, 249)
    assert ab["crossed"]["detected_family"] > 0
    assert ab["design"]["family"]["max_power"] == pytest.approx(0.54855, abs=1e-4)
    assert a["design"]["family"]["distance"] == 0
    assert ab["crossed"]["false_accusation"] <= ab["n"] - ab["true_kept"]
    assert sum(g["n"] for g in ab["crossed"]["cross"]) == 140
    assert ab["full"]["absent_support"] > 0
    cases = stress(140, 249)["cases"]
    assert cases["bounded_cell"]["cell_kept"] >= 110
    assert cases["bounded_cell"]["empty"] <= cases["off_grid"]["empty"]


def test_complete_tolerance_path():
    from scripts.run_specification_diagnosis import assess_fold

    fold = {
        "status": "diagnostic",
        "variants": [
            {"lagged_target": lag, "truth": [met], "error": err, "warnings": []}
            for lag, met, err in [
                (None, True, 1.0),
                (None, False, 0.5),
                ("y", True, 0.5),
                ("y", False, 2.0),
            ]
        ],
        "distances": np.zeros((4, 4)),
    }
    r = assess_fold(fold)
    assert [s["tolerance"] for s in r["path"]] == [0.0, 0.5, 1.0, 2.0]
    assert r["path"][0]["survivors"] == []
    assert r["path"][1]["action"] == "either revision"
    assert r["floor"]["specification"]["yes"]["index"] == 2
    assert r["path"][2]["specification"]["design"] == "identical predictions"
    fold["variants"][0]["warnings"].append("invalid")
    with pytest.raises(ValueError, match="domains"):
        assess_fold(fold)


def test_checkpoint_identity_and_resume(tmp_path, monkeypatch):
    from scripts import run_specification_diagnosis as run

    controls = run.diagnosis_controls

    def tiny(heights):
        return {"heights": heights}

    monkeypatch.setattr(controls, "simulate", tiny)
    monkeypatch.setattr(controls, "stress", dict)
    monkeypatch.setattr(controls, "fast_response", dict)
    with pytest.raises(ValueError, match="three"):
        run.run(tmp_path, tmp_path)
    first = run.run(tmp_path)

    def stop(heights):
        raise AssertionError("Should resume")

    monkeypatch.setattr(controls, "simulate", stop)
    assert run.run(tmp_path) == first
    monkeypatch.setattr(controls, "N", 7)
    with pytest.raises(ValueError, match="frozen artifact differs"):
        run.run(tmp_path)


def test_outside_support_can_masquerade_as_a_wrong_specification():
    from scripts.diagnosis_controls import fast_response

    cases = fast_response(150, 499)
    hidden = cases["without_switches"]
    assert cases["complete"]["distance"] > 10
    assert hidden["power_ceiling"] < 0.06
    assert hidden["limited"]["false_spec"] > 100
    assert hidden["expanded"]["aliased_pair_kept"] > 125
    assert hidden["expanded"]["false_spec"] < 15
    assert hidden["expanded"]["reviews"] <= hidden["expanded"]["false_spec"]


def test_excluded_rival_still_matters_for_action():
    keep = np.array([True, False, False])
    claims = (~keep)[:, None]
    for shift, review in [(0.1, []), (10.0, ["specification"])]:
        m = np.array([[0.0], [shift], [50.0]])
        r = diagnose(keep, claims, keep, cdist(m, m), gaussian_alpha=0.05)
        assert r["specification"]["status"] == "excluded"
        assert r["recommend_review"] == review
        assert r["specification"]["pair"] == [1, 0]
        assert ("specification" in r["need_better_data"]) == (not review)


def test_far_away_candidate_does_not_cancel_likelihood_difference():
    mu = np.array([[0.0], [1e8], [1e8 + 1]])
    y = [[1e8 + 1.2]]
    r = gaussian_region(mu, y, draws=1999, seed=4)
    p = gaussian_region(mu[[1, 2, 0]], y, draws=1999, seed=4)
    assert r.relative_p[0, 1] == p.relative_p[0, 0] > 0.04
    assert r.retained[0, 1] and p.retained[0, 0]


def test_portable_report_checks_identity(tmp_path):
    pytest.importorskip("matplotlib")
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts import diagnosis_controls as c
    from scripts.report_specification_diagnosis import render

    plan = sealed_write(tmp_path / "plan.json", {"simulation": True})
    sealed_write(
        tmp_path / "results.json",
        {
            "plan": plan["artifact_sha256"],
            "controls": {k: c.simulate(v, 30, 99) for k, v in c.DESIGNS.items()},
            "stress": c.stress(30, 99),
            "fast": c.fast_response(30, 99),
            "folds": {"fake<name>": {"variants": []}},
        },
    )
    html = render(tmp_path).read_text()
    assert "data:image/png" in html and "fake&lt;name&gt;" in html
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="digest differs"):
        render(tmp_path)
