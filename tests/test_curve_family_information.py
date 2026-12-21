"""Check the information limits independently of any benchmark or LLM reply."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.curve_families import information as info
from scripts.curve_families import parents, search


def test_bounds_are_sharp_for_each_direction_and_allow_redundancy():
    r = np.array([2.0, -1.0, 0.0, 3.0])
    q = info.basis(np.diag([2.0, 3.0, 0.0, 0.0]))
    d = np.array([[1, 0, 2], [0, 1, 0], [0, 1, 1], [0, 0, 0]])
    lo, hi = info.envelope(r, q, d)
    np.testing.assert_allclose(lo, [4, 0, 1])
    np.testing.assert_allclose(hi, [4, 16, 49])
    for x, k, bound in [(-3, 1, hi), (1, 1, lo), (-3, 2, lo), (3, 2, hi)]:
        other = np.array([2, -1, x, np.sqrt(9 - x * x)])
        np.testing.assert_allclose(q.T @ other, q.T @ r)
        assert other @ other == pytest.approx(r @ r)
        assert (other @ d[:, k]) ** 2 == pytest.approx(bound[k])
    with pytest.raises(ValueError, match="two unconstrained"):
        info.envelope(r, np.eye(4)[:, :3], d)


def test_marginals_cannot_identify_the_joint_rate():
    # Six constant-input events, with dy/dt = -y + h(u,v), y(0) = 0.
    u, v = np.repeat([-1, 1], 3), np.tile([-1, 0, 1], 2)
    h = np.column_stack([u * v, 3**0.5 * u * (v**2 - 2 / 3)])
    levels = np.column_stack([u == 1, u == -1, v == -1, v == 0, v == 1])
    times = np.array([0.2, 1.1, 3.6])
    changes = np.vstack([(1 - np.exp(-t)) * h for t in times])
    bins = np.column_stack([np.tile(levels, (3, 1)), np.repeat(np.eye(3), 6, axis=0)])
    np.testing.assert_allclose(bins.T @ changes, 0, atol=1e-13)
    gram = changes.T @ changes
    np.testing.assert_allclose(gram, np.eye(2) * gram[0, 0], atol=1e-13)
    q = info.basis(bins)
    r = changes[:, 0]
    others = list(info.alternatives(r, q, changes, np.array([False, True])))
    assert others[0][0] == "reflect" and others[1][0] == "rotate"
    r2 = others[1][1]
    assert np.linalg.norm(r) == pytest.approx(np.linalg.norm(r2))
    np.testing.assert_allclose(bins.T @ (r - r2), 0, atol=1e-13)
    assert np.argmax((r2 @ changes) ** 2) != np.argmax((r @ changes) ** 2)


def test_reconstruct_real_rank_from_fixed_parent_and_detect_drift():
    pytest.importorskip("casadi")
    from tests.test_curve_family_experiment import setup

    box = setup()
    before = deepcopy(box)
    case = box["case"]
    e = parents.engine(case, case["spec"])
    pool = search.menu(box["slots"], search.families("wide", 0))
    winner = search.rank(e, pool, set())["chosen"]
    result = info.diagnose(box, winner)
    assert box == before
    lo, hi = result["binding_envelope"]
    assert lo <= winner["local_reduction"] <= hi
    assert result["witness"]["other"]["family"] != winner["family"]
    assert result["witness"]["max_bin_sum_change"] < 1e-10
    assert all(0 <= v["fraction"] <= 1 for v in result["estimates"].values())
    with pytest.raises(ValueError, match="archived"):
        info.diagnose(box, winner | {"local_reduction": -1.0})
    with pytest.raises(ValueError, match="Missing archived"):
        info.diagnose(box, None)
    box["patterns"]["fraction_of_record"][0][0] += 1
    with pytest.raises(ValueError, match="saved error summary"):
        info.diagnose(box, winner)


def test_no_gain_stops_without_dividing_by_zero():
    pytest.importorskip("casadi")
    assert info.diagnose(info.positive.make("linear"), None)["fit"] is None
